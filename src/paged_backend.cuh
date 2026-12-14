// Shared metadata and device storage for the external prefill provider and
// custom decode. Updates are ordered on the same stream as graph replay.
struct PagedBackend {
    Resources& res;
    Shape s;
    Limits l;
    Pages pages;
    PrefillPlan plan;
    KVMap map;
    int *table, *schedule;
    B* rotary;
    Partial* partial;
    bool fa3;
    float* lse{};
    int* scratch{};
    int splits = 0;
    bool buckets = true;
    bool pack = true;
    bool separate = true, mixed = false;
    int sharing = 4;
    int mma = 0;
    int fa3_min = 0;
    bool packed_decode = false;
#ifdef FLASH_XQA
    int xqa_min = 0;
    bool use_xqa = false;
    B* packed_query{};
    char* xqa_workspace{};
#endif

    static int budget(Shape s) {
        if (auto text = std::getenv("FLASH_KV_TOKENS")) return std::stoi(text);
        size_t bytes, total;
        check(cudaMemGetInfo(&bytes, &total));
        return int(bytes * 3 / 4 / (4 * s.layers * s.kv()));
    }

    static int sms() {
        int device, n;
        check(cudaGetDevice(&device));
        check(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, device));
        return n;
    }

    PagedBackend(Resources& r, Shape shape, Limits limits, bool use_fa3 = false, int capacity = 0)
        : res(r), s(shape), l(limits),
          pages(l.slots, l.context, capacity ? capacity * Pages::size : budget(s)),
          plan(sms(), s.heads, l.slots, l.rows, pages.width), fa3(use_fa3) {
        if (auto v = std::getenv("FLASH_BUCKETS")) buckets = std::string(v) != "0";
        if (auto v = std::getenv("FLASH_PACK")) pack = std::string(v) != "0";
        if (auto v = std::getenv("FLASH_SEPARATE")) separate = std::string(v) != "0";
        if (auto v = std::getenv("FLASH_GQA")) sharing = std::stoi(v);
        if (auto v = std::getenv("FLASH_MMA")) mma = std::stoi(v);
        if (mma < 0 || mma > 2) throw std::invalid_argument("FLASH_MMA must be 0, 1, or 2");
        if (auto v = std::getenv("FLASH_FA3_DECODE")) fa3_min = std::stoi(v);
        if (fa3_min < 0 || (fa3_min && !fa3))
            throw std::invalid_argument("FLASH_FA3_DECODE requires fa3 and a nonnegative threshold");
        if (sharing != 1 && sharing != 2 && sharing != 4)
            throw std::invalid_argument("FLASH_GQA must be 1, 2 or 4");
        while ((s.heads / s.kv_heads) % sharing)
            sharing /= 2;
#ifdef FLASH_XQA
        if (auto v = std::getenv("FLASH_XQA")) xqa_min = std::stoi(v);
        if (xqa_min && fa3_min)
            throw std::invalid_argument("choose one decode provider, FLASH_XQA or FLASH_FA3_DECODE");
        if (xqa_min < 0 || (xqa_min && xqa_group() != s.heads / s.kv_heads))
            throw std::invalid_argument(
                "XQA requires a positive threshold and matching FLASH_EXEC_XQA_GROUP");
        if (xqa_min) {
            packed_query = res.allocate<B>(size_t(l.slots) * s.q());
            xqa_workspace = res.allocate<char>(128u << 20);
            check(cudaMemsetAsync(xqa_workspace, 0, 8u << 20, res.stream));
            check(cudaMemsetAsync(packed_query, 0, size_t(l.slots) * s.q() * sizeof(B), res.stream));
        }
#else
        if (auto v = std::getenv("FLASH_XQA"); v && std::string(v) != "0")
            throw std::invalid_argument("set FLASH_EXEC_XQA_GROUP to 2 or 4 in a Hopper build");
#endif
        table = res.allocate<int>(pages.map.size());
        map = {table, pages.width, s.kv_heads};
        schedule = res.allocate<int>(words() + 1);
        if (fa3) {
            lse = res.allocate<float>(size_t(l.rows) * s.heads);
            scratch = res.allocate<int>(4 * ((l.slots + 3) / 4 * 4) + 1);
        }
        rotary = res.allocate<B>(size_t(l.context) * head);
        partial = res.allocate<Partial>(size_t(l.slots) * pages.width * s.heads);
        for (auto& f : res.frames) {
            f.pages = res.allocate<int>(pages.map.size(), true);
            f.schedule = res.allocate<int>(words() + 1, true);
        }
        res.launch<init_rotary>(l.context, 64, rotary);
        check(cudaGetLastError());
    }
    size_t layer_stride() const { return size_t(pages.capacity) * Pages::size * s.kv(); }

    int words() const {
        int words = fa3 ? (2 + pages.width) * l.slots + 1 : plan.words();
#ifdef FLASH_XQA
        if (xqa_min) words = std::max(words, (1 + 2 * pages.width) * l.slots);
#endif
        return words;
    }

#ifdef FLASH_XQA
    void stage_xqa(std::span<const Row> rows, int padded, int* lengths) {
        static_assert(Pages::size == 256);
        // Virtual page stride is 128 vectors. Skip both halves of every
        // KV head when advancing from one physical HND page to the next.
        int* dst = lengths + l.slots;
        for (int i = 0; i < padded; ++i) {
            bool active = i < int(rows.size());
            lengths[i] = active ? rows[i].position + 1 : 1;
            for (int j = 0; j < pages.width; ++j) {
                int p = active ? pages.map[rows[i].slot * pages.width + j] : 0;
                *dst++ = p * 2 * s.kv_heads;
                *dst++ = p * 2 * s.kv_heads + 1;
            }
        }
        check(cudaMemcpyAsync(schedule, lengths, size_t(dst - lengths) * sizeof(int),
                              cudaMemcpyHostToDevice, res.stream));
    }
#endif

    void stage_fa3(std::span<const Row> rows, int* ptr, int first) {
        // Packed order may differ from slot order. Move the page IDs, never
        // the KV tensors. Empty groups pad the metadata to a graph-stable size.
        int* lengths = ptr + l.slots + 1;
        int* blocks = lengths + l.slots;
        int g = 0;
        for (int i = first; i < int(rows.size());) {
            if (g == l.slots) throw std::logic_error("non-contiguous query groups");
            int start = i, slot = rows[i].slot;
            while (i < int(rows.size()) && rows[i].slot == slot)
                ++i;
            ptr[g] = start;
            lengths[g] = rows[i - 1].position + 1;
            std::copy_n(pages.map.data() + slot * pages.width, pages.width, blocks + g * pages.width);
            ++g;
        }
        std::fill(ptr + g, ptr + l.slots + 1, int(rows.size()));
        std::fill(lengths + g, lengths + l.slots, 1);
        std::fill(blocks + g * pages.width, blocks + l.slots * pages.width, 0);
    }

    int stage(Staging& f, Batch b, bool capture) {
        if (pages.changed) {
            std::copy(pages.map.begin(), pages.map.end(), f.pages);
            check(cudaMemcpyAsync(table, f.pages, pages.map.size() * sizeof(int),
                                  cudaMemcpyHostToDevice, res.stream));
            pages.changed = false;
        }
        int n = int(b.rows.size());
        mixed = false;
        packed_decode = false;
#ifdef FLASH_XQA
        use_xqa = false;
#endif
        if (b.rows.size() != b.select.size()) {
            splits = 0;
            // A single-query slot would occupy a whole 128-row prefill
            // tile. Route the leading decode rows to the page reducer.
            int first = 0;
            if (separate && pages.width <= 8)
                while (first < n && b.rows[first].token == Row::previous)
                    ++first;
            if (first < 8) first = 0;
            mixed = first != 0;
            f.schedule[words()] = first;
            if (fa3)
                stage_fa3(b.rows, f.schedule, first);
            else
                plan.build(b.rows, f.schedule, first);
            check(cudaMemcpyAsync(schedule, f.schedule, (words() + 1) * sizeof(int),
                                  cudaMemcpyHostToDevice, res.stream));
            return n;
        }
        int max_len = 1;
        for (auto row : b.rows)
            max_len = std::max(max_len, row.position + 1);
        splits = 1;
        while (splits < Pages::count(max_len))
            splits *= 2;
        splits = std::min(splits, pages.width);
        int padded = capture && buckets && n > 16 ? std::min(l.slots, (n + 15) / 16 * 16) : n;
#ifdef FLASH_XQA
        if (xqa_min && padded >= xqa_min) {
            use_xqa = true;
            stage_xqa(b.rows, padded, f.schedule);
        }
#endif
        if (fa3_min && padded >= fa3_min) {
            packed_decode = true;
            // Metadata is indexed in packed row order. A padded row has
            // no write side effects and a valid one-token read only.
            stage_fa3(b.rows, f.schedule, 0);
            check(cudaMemcpyAsync(schedule, f.schedule, words() * sizeof(int), cudaMemcpyHostToDevice,
                                  res.stream));
        }
        return padded;
    }

    template <int G> void decode(int n, B* tmp, B* k, B* v, B* out, Row* rows) {
        int tiles = mixed ? pages.width : splits;
        const int* active = mixed ? schedule + words() : nullptr;
        if (G == 4 && mma == 2)
            res.launch<decode_mma4<true>>(n * (s.heads / G) * tiles, 256, tmp, k, v, partial, rows, map,
                                          s.heads, tiles, active);
        else if (G == 4 && mma)
            res.launch<decode_mma4<false>>(n * (s.heads / G) * tiles, 256, tmp, k, v, partial, rows,
                                           map, s.heads, tiles, active);
        else
            res.launch<decode_pages<G>>(n * (s.heads / G) * tiles, 256, tmp, k, v, partial, rows, map,
                                        s.heads, tiles, active);
        res.launch<merge_pages>(n * s.heads, 32, partial, out, rows, s.heads, tiles, active);
    }
    void attention(int layer, int n, B* tmp, const B* qw, const B* kw, B* k, B* v, B* out, Row* rows) {
        int warps = n * (s.heads + s.kv_heads);
#ifdef FLASH_XQA
        if (use_xqa) {
            res.launch<prepare_pages<4, true>>((warps + 3) / 4, 128, tmp, qw, kw, k, v, rows, map,
                                               s.heads, rotary, n, packed_query);
            check(xqa_decode(plan.sms, s.kv_heads, n, pages.width * Pages::size, packed_query, k, v,
                             out, schedule, schedule + l.slots, xqa_workspace, res.stream));
            return;
        }
#endif
        if (n <= 16)
            res.launch<prepare_pages<1>>(warps, 32, tmp, qw, kw, k, v, rows, map, s.heads, rotary, n,
                                         static_cast<B*>(nullptr));
        else
            res.launch<prepare_pages<4>>((warps + 3) / 4, 128, tmp, qw, kw, k, v, rows, map, s.heads,
                                         rotary, n, static_cast<B*>(nullptr));
#ifdef FLASH_FA3
        if (packed_decode) {
            check(fa3_attention(tmp, k, v, out, n, s.kv_heads, l.slots, pages.capacity, plan, schedule,
                                lse, scratch, layer == 0, true, res.stream));
            return;
        }
#endif
        if (mixed || splits > 1) {
            int count = std::min(n, l.slots);
            if (sharing == 4)
                decode<4>(count, tmp, k, v, out, rows);
            else if (sharing == 2)
                decode<2>(count, tmp, k, v, out, rows);
            else
                decode<1>(count, tmp, k, v, out, rows);
            if (!mixed) return;
        }
#ifdef FLASH_FA3
        if (splits == 0 && fa3) {
            check(fa3_attention(tmp, k, v, out, n, s.kv_heads, l.slots, pages.capacity, plan, schedule,
                                lse, scratch, layer == 0, false, res.stream));
            return;
        }
#endif
        if (splits == 0)
            check(paged_prefill(tmp, k, v, out, n, s.kv_heads, table, plan, schedule, res.stream));
        else if (splits == 1)
            res.launch<decode_short>(n * s.heads, 256, tmp, k, v, out, rows, map, s.heads);
    }
};
