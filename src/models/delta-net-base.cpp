#include "models.h"

#include "llama-impl.h"
#include "llama-memory-recurrent.h"

llm_build_delta_net_base::llm_build_delta_net_base(const llm_graph_params & params) : llm_graph_context(params) {}

std::pair<ggml_tensor *, ggml_tensor *> llm_build_delta_net_base::build_delta_net(
        ggml_tensor * q,
        ggml_tensor * k,
        ggml_tensor * v,
        ggml_tensor * g,
        ggml_tensor * b,
        ggml_tensor * s) {
    const int64_t S_k      = q->ne[0];
    const int64_t H_k      = q->ne[1];
    const int64_t n_tokens = q->ne[2];
    const int64_t n_seqs   = q->ne[3];

    const int64_t S_v = v->ne[0];
    const int64_t H_v = v->ne[1];

    GGML_ASSERT(S_k == S_v);
    GGML_ASSERT(H_v % H_k == 0);

    GGML_ASSERT(q->ne[0] == S_k && q->ne[1] == H_k && q->ne[2] == n_tokens && q->ne[3] == n_seqs);
    GGML_ASSERT(k->ne[0] == S_k && k->ne[1] == H_k && k->ne[2] == n_tokens && k->ne[3] == n_seqs);
    GGML_ASSERT(v->ne[0] == S_v && v->ne[1] == H_v && v->ne[2] == n_tokens && v->ne[3] == n_seqs);

    GGML_ASSERT(g->ne[0] == 1   || g->ne[0] == S_v);
    GGML_ASSERT(                   g->ne[1] == H_v && g->ne[2] == n_tokens && g->ne[3] == n_seqs);
    GGML_ASSERT(b->ne[0] == 1   && b->ne[1] == H_v && b->ne[2] == n_tokens && b->ne[3] == n_seqs);
    GGML_ASSERT(s->ne[0] == S_v && s->ne[1] == S_v && s->ne[2] == H_v      && s->ne[3] == n_seqs);

    // output carries the final state. state s is 4D [S_v, S_v, H_v, n_seqs].
    ggml_tensor * result = ggml_gated_delta_net_ext(ctx0, q, k, v, g, b, s, nullptr, nullptr, nullptr, nullptr, false);
    ggml_tensor * output = ggml_view_4d(ctx0, result,
            S_v, H_v, n_tokens, n_seqs,
            ggml_row_size(result->type, S_v),
            ggml_row_size(result->type, S_v * H_v),
            ggml_row_size(result->type, S_v * H_v * n_tokens), 0);

    ggml_tensor * new_state = ggml_view_4d(ctx0, result,
            S_v, S_v, H_v, n_seqs,
            ggml_row_size(result->type, S_v),
            ggml_row_size(result->type, S_v * S_v),
            ggml_row_size(result->type, S_v * S_v * H_v),
            ggml_row_size(result->type, S_v * H_v * n_tokens * n_seqs));

    return {output, new_state};
}

std::pair<ggml_tensor *, ggml_tensor *> llm_build_delta_net_base::build_gdn_snap(
        ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, ggml_tensor * g, ggml_tensor * b, ggml_tensor * s,
        const std::function<ggml_tensor *(ggml_tensor *, ggml_tensor *, ggml_tensor *, ggml_tensor *, ggml_tensor *)> & seg0,
        ggml_tensor * snap_s) {
    const int64_t S_v = v->ne[0];
    const int64_t H_v = v->ne[1];
    const int64_t n   = v->ne[2];
    GGML_ASSERT(v->ne[3] == 1 && snap_s != nullptr);

    const auto tok = [&](ggml_tensor * t, int64_t t0, int64_t len) {
        return ggml_view_4d(ctx0, t, t->ne[0], t->ne[1], len, 1, t->nb[1], t->nb[2], t->nb[3], t0*t->nb[2]);
    };
    const size_t n_embd_s = (size_t) S_v*S_v*H_v;

    ggml_tensor * out   = nullptr;
    ggml_tensor * state = s;
    int64_t t0 = 0;
    for (size_t i = 0; i <= snap_at.size(); ++i) {
        const int64_t t1 = i < snap_at.size() ? snap_at[i] : n;
        if (t1 > t0) {
            ggml_tensor * qs = tok(q, t0, t1 - t0);
            ggml_tensor * ks = tok(k, t0, t1 - t0);
            ggml_tensor * vs = tok(v, t0, t1 - t0);
            ggml_tensor * gs = tok(g, t0, t1 - t0);
            ggml_tensor * bs = tok(b, t0, t1 - t0);
            ggml_tensor * r = t0 == 0 ? seg0(qs, ks, vs, gs, bs)
                : ggml_gated_delta_net_ext(ctx0, qs, ks, vs, gs, bs, state, nullptr, nullptr, nullptr, nullptr, false);
            ggml_tensor * o = ggml_view_4d(ctx0, r, S_v, H_v, t1 - t0, 1,
                    ggml_row_size(r->type, S_v), ggml_row_size(r->type, S_v*H_v), ggml_row_size(r->type, S_v*H_v*(t1 - t0)), 0);
            state = ggml_view_4d(ctx0, r, S_v, S_v, H_v, 1,
                    ggml_row_size(r->type, S_v), ggml_row_size(r->type, S_v*S_v), ggml_row_size(r->type, n_embd_s),
                    ggml_row_size(r->type, S_v*H_v*(t1 - t0)));
            out = out == nullptr ? o : ggml_concat(ctx0, out, o, 2);
            t0 = t1;
        }
        if (i < snap_at.size()) {
            ggml_tensor * dst = ggml_view_1d(ctx0, snap_s, n_embd_s, (snap_base + i)*snap_s->nb[1]);
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, ggml_reshape_1d(ctx0, state, n_embd_s), dst));
        }
    }
    return { out, state };
}

void llm_build_delta_net_base::build_snap_window(ggml_tensor * cols, int64_t n_win, ggml_tensor * snap, bool time_major) {
    if (snap == nullptr) {
        return;
    }
    const size_t esz = ggml_element_size(cols);
    for (size_t i = 0; i < snap_at.size(); ++i) {
        const int64_t k = snap_at[i];
        ggml_tensor * src;
        ggml_tensor * dst;
        if (time_major) {
            const int64_t ch = cols->ne[1];
            src = ggml_view_2d(ctx0, cols, n_win, ch, cols->nb[1], k*esz);
            dst = ggml_view_2d(ctx0, snap, n_win, ch, n_win*ggml_element_size(snap), (snap_base + i)*snap->nb[1]);
        } else {
            const int64_t ch = cols->ne[0];
            src = ggml_view_2d(ctx0, cols, ch, n_win, cols->nb[1], k*cols->nb[1]);
            dst = ggml_view_2d(ctx0, snap, ch, n_win, ch*ggml_element_size(snap), (snap_base + i)*snap->nb[1]);
        }
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, src, dst));
    }
}

void llm_build_delta_net_base::build_snap_window_split(ggml_tensor * win, ggml_tensor * x, int64_t n_win, ggml_tensor * snap, bool time_major) {
    if (snap == nullptr) {
        return;
    }
    const int64_t ch  = x->ne[0];
    const size_t  esd = ggml_element_size(snap);
    // dst columns [d0, d0 + len) of slot j from window columns [w0, w0 + len) or token columns [t0, t0 + len)
    const auto put = [&](ggml_tensor * src, size_t j, int64_t d0) {
        const int64_t len = time_major ? src->ne[0] : src->ne[1];
        ggml_tensor * dst = time_major
            ? ggml_view_2d(ctx0, snap, len, ch, n_win*esd, j*snap->nb[1] + d0*esd)
            : ggml_view_2d(ctx0, snap, ch, len, ch*esd, j*snap->nb[1] + d0*ch*esd);
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, src, dst));
    };
    const auto xcols = [&](int64_t t0, int64_t len) {
        ggml_tensor * c = ggml_view_2d(ctx0, x, ch, len, x->nb[1], t0*x->nb[1]);
        return time_major ? ggml_transpose(ctx0, c) : c;
    };
    for (size_t i = 0; i < snap_at.size(); ++i) {
        const int64_t k = snap_at[i];
        const size_t  j = snap_base + i;
        if (k >= n_win) {
            put(xcols(k - n_win, n_win), j, 0);
            continue;
        }
        ggml_tensor * w = time_major
            ? ggml_view_2d(ctx0, win, n_win - k, ch, win->nb[1], k*ggml_element_size(win))
            : ggml_view_2d(ctx0, win, ch, n_win - k, win->nb[1], k*win->nb[1]);
        put(w, j, 0);
        put(xcols(0, k), j, n_win - k);
    }
}

ggml_tensor * llm_build_delta_net_base::build_conv_state(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        qkv_mixed,
        int64_t              conv_kernel_size,
        int64_t              conv_channels,
        int                  il) {
    const int64_t n_seqs = ubatch.n_seqs;

    if (cparams.rs_replay) {
        return build_conv_state_replay(inp, conv_states_all, qkv_mixed, conv_kernel_size - 1, conv_channels, il);
    }

    ggml_tensor * conv_states = build_rs(inp, conv_states_all, hparams.n_embd_r(), n_seqs);
    cb(conv_states, "conv_states", il);

    conv_states = ggml_reshape_3d(ctx0, conv_states, conv_kernel_size - 1, conv_channels, n_seqs);
    cb(conv_states, "conv_states_reshaped", il);

    qkv_mixed = ggml_transpose(ctx0, qkv_mixed);
    cb(qkv_mixed, "qkv_mixed_transposed", il);

    ggml_tensor * conv_input = ggml_concat(ctx0, conv_states, qkv_mixed, 0);
    cb(conv_input, "conv_input", il);

    build_conv_state_store(inp, conv_states_all, conv_input, conv_kernel_size - 1, 0);

    return conv_input;
}

// qkv selects one third of the shared convolution state row: Q, K or V.
ggml_tensor * llm_build_delta_net_base::build_kda_conv1d(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        conv_states_seq,
        int64_t              qkv,
        ggml_tensor *        x_proj,
        ggml_tensor *        conv_w,
        int64_t              d_conv,
        int64_t              head_dim,
        int64_t              n_heads,
        int64_t              n_seq_tokens,
        int64_t              n_seqs,
        int                  il) {
    const int64_t d_inner         = head_dim * n_heads;
    const int64_t conv_state_size = (d_conv - 1) * d_inner;
    const int64_t n_embd_r_total  = 3 * conv_state_size;

    ggml_tensor * x_3d = ggml_reshape_3d(ctx0, x_proj, d_inner, n_seq_tokens, n_seqs);

    ggml_tensor * conv_x = nullptr;
    if (cparams.rs_replay) {
        // the row holds the q, k and v conv histories one after the other
        conv_x = build_conv_state_replay(inp, conv_states_all, x_3d, d_conv - 1, d_inner, il, conv_states_seq, qkv);
    } else {
        ggml_tensor * conv_state = ggml_view_3d(ctx0, conv_states_seq, d_conv - 1, d_inner, n_seqs,
            (d_conv - 1)   * ggml_element_size(conv_states_seq),
            n_embd_r_total * ggml_element_size(conv_states_seq),
            qkv * conv_state_size * ggml_element_size(conv_states_seq));

        conv_x = ggml_concat(ctx0, conv_state, ggml_transpose(ctx0, x_3d), 0);

        build_conv_state_store(inp, conv_states_all, conv_x, d_conv - 1,
            ggml_row_size(conv_states_all->type, qkv * conv_state_size));
    }

    ggml_tensor * conv_weight = ggml_reshape_2d(ctx0, conv_w, d_conv, d_inner);
    ggml_tensor * conv_out    = ggml_ssm_conv(ctx0, conv_x, conv_weight);
    conv_out = ggml_reshape_2d(ctx0, conv_out, d_inner, n_tokens);
    conv_out = ggml_silu(ctx0, conv_out);

    return ggml_reshape_4d(ctx0, conv_out, head_dim, n_heads, n_seq_tokens, n_seqs);
}

// [TAG_RECURRENT_REPLAY]
// Every ubatch builds the same nodes, with or without pending tokens, so the allocation planned at reserve time
// stays valid and the scheduler never re-plans. rs_replay_keep() is shared with the direct conv (models.h).

ggml_tensor * llm_build_delta_net_base::build_conv_state_replay(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        x,
        int64_t              n_conv,
        int64_t              channels,
        int                  il,
        ggml_tensor *        hist_rows,
        int64_t              blk) {
    const auto * mctx_cur = inp->mctx;

    const auto kv_head = mctx_cur->get_head();

    const int64_t n_hist       = n_conv + cparams.n_rs_seq + 1;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    GGML_ASSERT(conv_states_all->ne[0] % (channels*n_hist) == 0);
    const int64_t n_blk = conv_states_all->ne[0] / (channels*n_hist);

    GGML_ASSERT(blk >= 0 && blk < n_blk);
    GGML_ASSERT(x->ne[0] == channels && x->ne[1] == n_seq_tokens && x->ne[2] == n_seqs);
    GGML_ASSERT(n_conv <= inp->n_conv);

    if (hist_rows == nullptr) {
        hist_rows = build_rs(inp, conv_states_all, conv_states_all->ne[0], n_seqs);
    }
    GGML_ASSERT(hist_rows->ne[0] == conv_states_all->ne[0] && hist_rows->ne[1] == n_seqs);

    // channels first: [window | pending], the histories of a row one after the other
    ggml_tensor * hist = nullptr;
    if (n_blk == 1) {
        hist = ggml_reshape_3d(ctx0, hist_rows, channels, n_hist, n_seqs);
    } else {
        hist = ggml_reshape_4d(ctx0, hist_rows, channels, n_hist, n_blk, n_seqs);
        hist = ggml_view_3d(ctx0, hist, channels, n_hist, n_seqs, hist->nb[1], hist->nb[3], blk*hist->nb[2]);
    }
    cb(hist, "conv_hist", il);

    ggml_tensor * win_cols = n_conv == inp->rep_cols_r->ne[0] ? inp->rep_cols_r : inp->rep_cols_p;
    GGML_ASSERT(win_cols && win_cols->ne[0] == n_conv);

    // [channels, n_conv + n_seq_tokens]: the window after the kept pending tokens, then the new tokens
    // (built channels first, a transposed concat is much slower than a concat and a transpose)
    ggml_tensor * cols = ggml_concat(ctx0, ggml_get_rows(ctx0, hist, win_cols), x, 1);

    ggml_tensor * conv_input = ggml_cont(ctx0, ggml_transpose(ctx0, cols));
    cb(conv_input, "conv_input", il);

    if (!snap_at.empty() && n_blk == 1 && !rs_replay_keep(cparams.n_rs_seq, n_seq_tokens)) {
        ggml_tensor * snap = conv_states_all == mctx_cur->get_r_l(il) ? mctx_cur->get_snap_r_l(il)
                           : conv_states_all == mctx_cur->get_p_l(il) ? mctx_cur->get_snap_p_l(il) : nullptr;
        build_snap_window(cols, n_conv, snap, false);
    }

    // keep: the new tokens stay pending behind the committed window, else commit the last n_conv columns
    const int64_t n_dst = rs_replay_keep(cparams.n_rs_seq, n_seq_tokens) ? n_conv + n_seq_tokens : n_conv;

    ggml_tensor * tail = ggml_view_3d(ctx0, cols, channels, n_dst, n_seqs, cols->nb[1], cols->nb[2],
            (n_conv + n_seq_tokens - n_dst)*cols->nb[1]);
    // the rows as [channels, n_blk*n_hist, cells], so that the view of the ubatch cells keeps their strides (-sm tensor)
    ggml_tensor * hist_all = ggml_reshape_3d(ctx0, conv_states_all, channels, n_blk*n_hist, conv_states_all->ne[1]);
    ggml_tensor * hist_dst = ggml_view_3d(ctx0, hist_all, channels, n_dst, n_seqs, hist_all->nb[1], hist_all->nb[2],
            kv_head*hist_all->nb[2] + blk*n_hist*hist_all->nb[1]);
    ggml_build_forward_expand(gf, ggml_cpy(ctx0, tail, hist_dst));

    return conv_input;
}

ggml_tensor * llm_build_delta_net_base::build_recurrent_attn_replay(
        llm_graph_input_rs * inp,
        ggml_tensor *        ssm_states_all,
        ggml_tensor *        q,
        ggml_tensor *        k,
        ggml_tensor *        v,
        ggml_tensor *        g,
        ggml_tensor *        b,
        ggml_tensor *        s,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const auto kv_head = mctx_cur->get_head();

    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    const int64_t S_k = k->ne[0];
    const int64_t H_k = k->ne[1];
    const int64_t S_v = v->ne[0];
    const int64_t H_v = v->ne[1];
    const int64_t g0  = g->ne[0];

    const size_t row_size = ggml_row_size(ssm_states_all->type, hparams.n_embd_s());

    const int64_t n_steps  = hparams.ssm_householder_count > 0 ? hparams.ssm_householder_count : 1;
    const int64_t n_tokens = v->ne[2];
    const int64_t n_pend   = (cparams.n_rs_seq + 1)*n_steps;

    GGML_ASSERT(n_tokens == n_seq_tokens*n_steps);

    // the pending inputs of the cells: k [S_k, H_k, n_pend], v [S_v, H_v, n_pend], gb [g0, H_v, 2*n_pend] (the gates,
    // then the betas). The views of the ubatch cells keep the strides of these 4D views, so that -sm tensor can split
    // them by heads
    ggml_tensor * spk  = mctx_cur->get_spk_l(il);
    ggml_tensor * spv  = mctx_cur->get_spv_l(il);
    ggml_tensor * spgb = mctx_cur->get_spgb_l(il);

    ggml_tensor * ck  = ggml_reshape_4d(ctx0, spk,  S_k, H_k,   n_pend, spk->ne[1]);
    ggml_tensor * cv  = ggml_reshape_4d(ctx0, spv,  S_v, H_v,   n_pend, spv->ne[1]);
    ggml_tensor * cgb = ggml_reshape_4d(ctx0, spgb, g0,  H_v, 2*n_pend, spgb->ne[1]);

    const auto gather = [&](ggml_tensor * rows, ggml_tensor * c) {
        // the gdn op can store the new inputs into these rows while it replays them, so it reads a copy
        return ggml_reshape_4d(ctx0, build_rs(inp, rows, rows->ne[0], n_seqs, nullptr, true), c->ne[0], c->ne[1], c->ne[2], n_seqs);
    };

    ggml_tensor * pk  = gather(spk,  ck);
    ggml_tensor * pv  = gather(spv,  cv);
    ggml_tensor * pgb = gather(spgb, cgb);

    const bool keep = rs_replay_keep(cparams.n_rs_seq, n_seq_tokens);

    ggml_tensor * state_dst = ggml_view_2d(ctx0, ssm_states_all, hparams.n_embd_s(), n_seqs, ssm_states_all->nb[1], kv_head*row_size);

    // store the inputs of the new tokens as pending; only used when keep, a longer ubatch stores its first n_pend tokens
    const auto store_inputs = [&]() {
        const int64_t n_st = std::min(n_seq_tokens*n_steps, n_pend);

        const auto store = [&](ggml_tensor * x, ggml_tensor * c, int64_t t0) {
            ggml_tensor * x_st = ggml_view_4d(ctx0, x, x->ne[0], x->ne[1], n_st, n_seqs, x->nb[1], x->nb[2], x->nb[3], 0);
            ggml_tensor * dst  = ggml_view_4d(ctx0, c, x->ne[0], x->ne[1], n_st, n_seqs, c->nb[1], c->nb[2], c->nb[3],
                    kv_head*c->nb[3] + t0*c->nb[2]);
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, x_st, dst));
        };

        store(k, ck,  0);
        store(v, cv,  0);
        store(g, cgb, 0);
        store(b, cgb, n_pend);
    };

    if (!snap_at.empty() && !keep) {
        const auto seg0 = [&](ggml_tensor * qs, ggml_tensor * ks, ggml_tensor * vs, ggml_tensor * gs, ggml_tensor * bs) {
            return ggml_gated_delta_net_ext(ctx0, qs, ks, vs, gs, bs, s, pk, pv, pgb, inp->rep_n, false);
        };
        auto [output, fin] = build_gdn_snap(q, k, v, g, b, s, seg0, mctx_cur->get_snap_s_l(il));
        cb(output, "attn_output", il);
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, ggml_reshape_2d(ctx0, fin, hparams.n_embd_s(), n_seqs), state_dst));
        store_inputs();
        return output;
    }

    // the gdn op replays the kept pending tokens, then runs the new tokens
    ggml_tensor * result = ggml_gated_delta_net_ext(ctx0, q, k, v, g, b, s, pk, pv, pgb, inp->rep_n, keep);

    ggml_tensor * output = ggml_view_4d(ctx0, result, S_v, H_v, n_tokens, n_seqs,
            ggml_row_size(result->type, S_v),
            ggml_row_size(result->type, S_v*H_v),
            ggml_row_size(result->type, S_v*H_v*n_tokens), 0);
    cb(output, "attn_output", il);

    // keep: the state after the replay, else the final state
    ggml_tensor * new_state = ggml_view_2d(ctx0, result, hparams.n_embd_s(), n_seqs,
            ggml_row_size(result->type, hparams.n_embd_s()),
            ggml_row_size(result->type, S_v*H_v*n_tokens*n_seqs));
    ggml_build_forward_expand(gf, ggml_cpy(ctx0, new_state, state_dst));

    store_inputs();

    return output;
}

ggml_tensor * llm_build_delta_net_base::build_recurrent_attn(
        llm_graph_input_rs * inp,
        ggml_tensor *        ssm_states_all,
        ggml_tensor *        q,
        ggml_tensor *        k,
        ggml_tensor *        v,
        ggml_tensor *        g,
        ggml_tensor *        b,
        ggml_tensor *        s,
        int                  il) {
    if (cparams.rs_replay) {
        return build_recurrent_attn_replay(inp, ssm_states_all, q, k, v, g, b, s, il);
    }

    // a rollback replays the kept tokens, the gdn op does not write state snapshots
    GGML_ASSERT(cparams.n_rs_seq == 0);

    const auto    kv_head = inp->mctx->get_head();
    const int64_t n_seqs  = s->ne[3];

    std::pair<ggml_tensor *, ggml_tensor *> attn_out;
    if (!snap_at.empty()) {
        const auto seg0 = [&](ggml_tensor * qs, ggml_tensor * ks, ggml_tensor * vs, ggml_tensor * gs, ggml_tensor * bs) {
            return ggml_gated_delta_net_ext(ctx0, qs, ks, vs, gs, bs, s, nullptr, nullptr, nullptr, nullptr, false);
        };
        attn_out = build_gdn_snap(q, k, v, g, b, s, seg0, inp->mctx->get_snap_s_l(il));
    } else {
        attn_out = build_delta_net(q, k, v, g, b, s);
    }
    ggml_tensor * output    = attn_out.first;
    ggml_tensor * new_state = attn_out.second;
    cb(output, "attn_output", il);
    cb(new_state, "new_state", il);

    ggml_build_forward_expand(gf,
            ggml_cpy(ctx0, new_state,
                ggml_view_2d(ctx0, ssm_states_all, hparams.n_embd_s(), n_seqs, ssm_states_all->nb[1],
                    kv_head * hparams.n_embd_s() * ggml_element_size(ssm_states_all))));

    return output;
}
