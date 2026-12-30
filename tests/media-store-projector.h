#pragma once

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama-cpp.h"

//
// [media-store] a projector that tokenizes a placeholder image: the chunk size probe and the header-only path
//

// deepseek41v threw on a placeholder entry in preprocess(), so the store's max-chunk probe found no chunk and every
// image fell back to decoding at tokenization. A small mmproj written the way tests/test-mtmd-model.cpp does it.
struct media_test_mmproj {
    gguf_context_ptr gguf{gguf_init_empty()};
    std::vector<ggml_context_ptr> ctxs;

    void kv_u32(const std::string & key, uint32_t v) { gguf_set_val_u32(gguf.get(), key.c_str(), v); }
    void kv_f32(const std::string & key, float v)    { gguf_set_val_f32(gguf.get(), key.c_str(), v); }
    void kv_bool(const std::string & key, bool v)    { gguf_set_val_bool(gguf.get(), key.c_str(), v); }
    void kv_str(const std::string & key, const char * v) { gguf_set_val_str(gguf.get(), key.c_str(), v); }
    void kv_arr_f32(const std::string & key, const std::vector<float> & v) {
        gguf_set_arr_data(gguf.get(), key.c_str(), GGUF_TYPE_FLOAT32, v.data(), v.size());
    }

    void tensor(const std::string & name, const std::vector<int64_t> & ne, float value = 0.0f) {
        int64_t n = 1;
        for (int64_t v : ne) {
            n *= v;
        }
        ggml_init_params params = { ggml_tensor_overhead() + (size_t) n * sizeof(float), nullptr, false };
        ggml_context * ctx = ggml_init(params);
        ctxs.emplace_back(ctx);
        int64_t dims[4] = { 1, 1, 1, 1 };
        for (size_t i = 0; i < ne.size(); i++) {
            dims[i] = ne[i];
        }
        ggml_tensor * t = ggml_new_tensor(ctx, GGML_TYPE_F32, (int) ne.size(), dims);
        ggml_set_name(t, name.c_str());
        float * data = (float *) t->data;
        for (int64_t i = 0; i < n; i++) {
            data[i] = value;
        }
        gguf_add_tensor(gguf.get(), t);
    }

    void norm(const std::string & name, int64_t n) {
        tensor(name, { n }, 1.0f);
    }
};

static void media_test_write_deepseek41v(const std::string & fname) {
    media_test_mmproj w;
    const uint32_t n_embd     = 64;
    const uint32_t n_head     = 2;
    const uint32_t n_ff       = 128;
    const uint32_t n_layer    = 2;
    const uint32_t n_proj     = 128;
    const uint32_t patch_size = 16;
    const uint32_t n_merge    = 3;
    const int64_t  n_mid      = 2 * n_embd;

    w.kv_bool("clip.has_vision_encoder", true);
    w.kv_str ("clip.projector_type", "deepseek41v");
    w.kv_u32 ("clip.vision.embedding_length", n_embd);
    w.kv_u32 ("clip.vision.attention.head_count", n_head);
    w.kv_u32 ("clip.vision.feed_forward_length", n_ff);
    w.kv_u32 ("clip.vision.block_count", n_layer);
    w.kv_u32 ("clip.vision.projection_dim", n_proj);
    w.kv_f32 ("clip.vision.attention.layer_norm_epsilon", 1e-6f);
    w.kv_u32 ("clip.vision.image_size", patch_size * n_merge * 16);
    w.kv_u32 ("clip.vision.patch_size", patch_size);
    w.kv_arr_f32("clip.vision.image_mean", { 0.5f, 0.5f, 0.5f });
    w.kv_arr_f32("clip.vision.image_std",  { 0.5f, 0.5f, 0.5f });
    w.kv_bool("clip.use_silu", true);
    w.kv_u32 ("clip.vision.projector.scale_factor", n_merge);
    w.kv_u32 ("clip.vision.image_min_pixels", 16 * patch_size * patch_size * n_merge * n_merge);

    w.tensor("v.patch_embd.weight", { patch_size, patch_size, 3, n_embd });
    w.tensor("v.patch_embd.bias", { n_embd });
    for (uint32_t il = 0; il < n_layer; il++) {
        const std::string b = "v.blk." + std::to_string(il) + ".";
        w.tensor(b + "attn_qkv.weight", { n_embd, 3 * n_embd });
        w.tensor(b + "attn_out.weight", { n_embd, n_embd });
        w.norm  (b + "ln1.weight", n_embd);
        w.norm  (b + "ln2.weight", n_embd);
        w.tensor(b + "ffn_up.weight",   { n_embd, n_ff });
        w.tensor(b + "ffn_gate.weight", { n_embd, n_ff });
        w.tensor(b + "ffn_down.weight", { n_ff, n_embd });
    }
    w.norm("v.post_ln.weight", n_embd);
    w.tensor("mm.1.weight", { (int64_t) n_merge * n_merge * n_embd, n_mid });
    w.tensor("mm.1.bias",   { n_mid });
    w.tensor("mm.2.weight", { n_mid, n_proj });
    w.tensor("mm.2.bias",   { n_proj });
    w.tensor("v.image_newline",        { n_proj });
    w.tensor("v.token_embd.img_start", { n_proj });
    w.tensor("v.token_embd.img_end",   { n_proj });

    gguf_write_to_file(w.gguf.get(), fname.c_str(), false);
}

static void media_test_text_tensor_data(ggml_tensor * t, void *) {
    std::vector<float> data(ggml_nelements(t), 0.0f);
    GGML_ASSERT(t->type == GGML_TYPE_F32);
    ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
}

static llama_model_ptr media_test_text_model(uint32_t n_embd) {
    gguf_context_ptr g(gguf_init_empty());
    const uint32_t n_vocab = 64;
    auto key = [](const char * k) { return std::string("llama.") + k; };
    gguf_set_val_str(g.get(), "general.architecture", "llama");
    gguf_set_val_u32(g.get(), key("context_length").c_str(),                   256);
    gguf_set_val_u32(g.get(), key("embedding_length").c_str(),                 n_embd);
    gguf_set_val_u32(g.get(), key("feed_forward_length").c_str(),              n_embd);
    gguf_set_val_u32(g.get(), key("block_count").c_str(),                      1);
    gguf_set_val_u32(g.get(), key("attention.head_count").c_str(),             2);
    gguf_set_val_f32(g.get(), key("attention.layer_norm_rms_epsilon").c_str(), 1e-5f);
    gguf_set_val_str(g.get(), "tokenizer.ggml.model", "test");

    std::vector<std::string> list(n_vocab);
    std::vector<const char *> ptrs(n_vocab);
    std::vector<float> scores(n_vocab, 0.0f);
    std::vector<int32_t> types(n_vocab, LLAMA_TOKEN_TYPE_NORMAL);
    for (uint32_t i = 0; i < n_vocab; i++) {
        list[i] = i == 0 ? "<s>" : "tok_" + std::to_string(i);
        if (i == 0) {
            types[i] = LLAMA_TOKEN_TYPE_CONTROL;
        }
        ptrs[i] = list[i].c_str();
    }
    gguf_set_arr_str (g.get(), "tokenizer.ggml.tokens", ptrs.data(), ptrs.size());
    gguf_set_arr_data(g.get(), "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
    gguf_set_arr_data(g.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_val_u32 (g.get(), "tokenizer.ggml.bos_token_id", 0);

    llama_model_params mparams = llama_model_default_params();
    ggml_backend_dev_t devices[] = { nullptr, nullptr };
    mparams.devices = devices;
    mparams.n_gpu_layers = 0;
    llama_model_ptr model(llama_model_init_from_user(g.get(), media_test_text_tensor_data, nullptr, mparams));
    if (!model) {
        throw std::runtime_error("failed to create the text model");
    }
    return model;
}

static void media_test_check_header(testing & t, mtmd_context * mctx, const std::string & name, const std::vector<uint8_t> & file) {
    const mtmd_helper_init_opt opt = mtmd_helper_init_opt_default();
    const std::string prompt = "Describe this image. " + std::string(mtmd_get_marker(mctx));

    mtmd::bitmap header(mtmd_helper_bitmap_init_placeholder_from_buf(file.data(), file.size()));
    t.assert_true(name + ": header bitmap", header.ptr != nullptr);

    server_tokens got = process_mtmd_prompt(mctx, prompt, { file }, opt, false);
    auto got_media = got.find_next_media_chunk(0);
    if (!t.assert_true(name + ": one media chunk", got_media.first != nullptr)) {
        return;
    }
    t.assert_true(name + ": tokenized from the header", got_media.first->file != nullptr);
    t.assert_true(name + ": header chunk has no data", mtmd_input_chunk_is_placeholder(got_media.first->meta.get()));
    t.assert_true(name + ": data decoded into the store", got_media.first->has_data());

    mtmd_helper_bitmap_wrapper dec = mtmd_helper_bitmap_init_from_buf(mctx, file.data(), file.size(), false, opt);
    if (!t.assert_true(name + ": decodes", dec.bitmap != nullptr)) {
        mtmd_helper_video_free(dec.video_ctx);
        return;
    }
    mtmd_bitmap * bitmaps[] = { dec.bitmap };
    mtmd_input_text text = { prompt.data(), prompt.size(), true, true };
    mtmd::input_chunks ref_chunks(mtmd_input_chunks_init());
    t.assert_equal(name + ": reference tokenizes", 0,
            mtmd_tokenize(mctx, ref_chunks.ptr.get(), &text, bitmaps, 1));
    server_tokens ref(ref_chunks, true);
    bool same_tokens = got.size() == ref.size();
    for (size_t i = 0; same_tokens && i < got.size(); i++) {
        same_tokens = got[i] == ref[i];
    }
    t.assert_true(name + ": same tokens", same_tokens);

    auto ref_media = ref.find_next_media_chunk(0);
    if (t.assert_true(name + ": reference media chunk", ref_media.first != nullptr)) {
        const mtmd_input_chunk * a = got_media.first->get();
        const mtmd_input_chunk * b = ref_media.first->get();
        t.assert_equal(name + ": same media tokens", mtmd_input_chunk_get_n_tokens(a), mtmd_input_chunk_get_n_tokens(b));
        t.assert_equal(name + ": same media positions", mtmd_input_chunk_get_n_pos(a), mtmd_input_chunk_get_n_pos(b));
        size_t na = 0, nb = 0;
        mtmd_input_chunk_save(a, nullptr, 0, &na);
        mtmd_input_chunk_save(b, nullptr, 0, &nb);
        std::vector<char> ba(na), bb(nb);
        size_t wa = 0, wb = 0;
        mtmd_input_chunk_save(a, ba.data(), ba.size(), &wa);
        mtmd_input_chunk_save(b, bb.data(), bb.size(), &wb);
        t.assert_true(name + ": same media metadata",
                na == nb && wa == na && wb == nb && memcmp(ba.data(), bb.data(), na) == 0);
    }
    mtmd_bitmap_free(dec.bitmap);
    if (dec.video_ctx) {
        mtmd_helper_video_free(dec.video_ctx);
    }
}

static const unsigned char MEDIA_TEST_PNG[] = {
    0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d, 0x49, 0x48, 0x44, 0x52,
    0x00, 0x00, 0x00, 0x40, 0x00, 0x00, 0x00, 0x30, 0x08, 0x02, 0x00, 0x00, 0x00, 0x2e, 0x29, 0xeb,
    0x48, 0x00, 0x00, 0x00, 0x44, 0x49, 0x44, 0x41, 0x54, 0x78, 0xda, 0xed, 0xcf, 0x01, 0x09, 0x00,
    0x20, 0x10, 0xc0, 0xc0, 0x09, 0xda, 0xd9, 0xf8, 0xb6, 0x10, 0x1e, 0x6e, 0xac, 0xc0, 0xad, 0xba,
    0xbb, 0x26, 0x7f, 0x1a, 0x1d, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xc0, 0xbf, 0x1e, 0x65, 0xdc, 0x03, 0x1d, 0x44, 0x65, 0x78,
    0xae, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
};

static void test_media_store_projector(testing & t) {
    ggml_backend_load_all();

    const std::string tag = std::to_string((long long) getpid());
    const std::string mmproj = (std::filesystem::temp_directory_path() / ("test-media-projector-" + tag + ".gguf")).string();
    const std::string log_path = (std::filesystem::temp_directory_path() / ("test-media-projector-" + tag + ".log")).string();
    media_test_write_deepseek41v(mmproj);
    common_log_set_file(common_log_main(), log_path.c_str());

    llama_model_ptr text_model = media_test_text_model(128);
    mtmd_context_params params = mtmd_context_params_default();
    params.use_gpu       = false;
    params.print_timings = false;
    params.n_threads     = 2;
    params.warmup        = false;
    mtmd_context * mctx = mtmd_init_from_file(mmproj.c_str(), text_model.get(), params);
    if (!t.assert_true("deepseek41v mmproj loads", mctx != nullptr)) {
        common_log_set_file(common_log_main(), nullptr);
        std::filesystem::remove(mmproj);
        std::filesystem::remove(log_path);
        return;
    }

    server_media_init(64, (size_t) 128 << 20);

    t.test("probe", [&](testing & t) {
        const size_t max_chunk = server_media_probe_max_chunk(mctx);
        t.assert_true("largest chunk is found", max_chunk > 0);

        // a large real image gets the biggest chunk this projector makes
        std::vector<uint8_t> rgb((size_t) 2048 * 2048 * 3, 128);
        mtmd::bitmap bmp(mtmd_bitmap_init(2048, 2048, rgb.data()));
        mtmd_input_part part = { nullptr, bmp.ptr.get() };
        const mtmd_input_part * parts[] = { &part };
        mtmd::input_chunks chunks(mtmd_input_chunks_init());
        t.assert_equal("tokenize a real image", 0, mtmd_tokenize_from_parts(mctx, chunks.ptr.get(), parts, 1, false));
        size_t real_chunk = 0;
        for (size_t i = 0; i < chunks.size(); i++) {
            if (mtmd_input_chunk_get_type(chunks[i]) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                real_chunk = mtmd_input_chunk_get_payload_bytes(chunks[i]);
            }
        }
        t.assert_true("real chunk has data", real_chunk > 0);
        t.assert_equal("probe equals the real chunk", real_chunk, max_chunk);
    });

    t.test("png header", [&](testing & t) {
        const std::vector<uint8_t> file(MEDIA_TEST_PNG, MEDIA_TEST_PNG + sizeof(MEDIA_TEST_PNG));
        media_test_check_header(t, mctx, "png", file);
    });

    t.test("jpeg header", [&](testing & t) {
        std::string path = __FILE__;
        const size_t pos = path.find_last_of("/\\");
        path = (pos == std::string::npos ? std::string(".") : path.substr(0, pos)) + "/../tools/mtmd/test-1.jpeg";
        std::ifstream fs(path, std::ios_base::binary);
        if (!t.assert_true("JPEG fixture is readable: " + path, fs.is_open())) {
            return;
        }
        const std::vector<uint8_t> file((std::istreambuf_iterator<char>(fs)), std::istreambuf_iterator<char>());
        media_test_check_header(t, mctx, "jpeg", file);
    });

    common_log_flush(common_log_main());
    common_log_set_file(common_log_main(), nullptr);
    {
        std::ifstream lf(log_path);
        const std::string log_text((std::istreambuf_iterator<char>(lf)), std::istreambuf_iterator<char>());
        const bool fell_back = log_text.find("tokenizing from the file headers failed") != std::string::npos;
        t.assert_true("no header fallback warning", !fell_back);
    }

    mtmd_free(mctx);
    std::filesystem::remove(mmproj);
    std::filesystem::remove(log_path);
}
