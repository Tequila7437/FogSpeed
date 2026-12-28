def gov6_update(
    st,
    t,
    v,
    score,
    venv,
    gate,
    see_thr,
    see_m,
    see_n,
    hold_s,
    a_brake,
    a_rec,
    latch,
    a_env,
    v_rel=0.0,
    v_stop=0.5,
):
    st = dict(st)
    win = list(st["win"])
    if score is not None:
        win.append(bool(score > see_thr))
        win = win[-see_n:]
        if sum(win) >= see_m:
            st["t_seen"] = t
    st["win"] = win
    brk = bool(
        gate
        and (
            sum(win) >= see_m
            and score is not None
            or (st["t_seen"] is not None and t - st["t_seen"] < hold_s - 1e-09)
        )
    )
    if gate and st["brk"] and (not brk) and (v < v_rel):
        brk = True
    if latch and gate and (st["latched"] or (st["brk"] and v < v_stop)):
        st["latched"] = True
        brk = True
    tgt = 0.0 if brk else venv
    dtc = max(t - st["t_cmd"], 0.0)
    vc = st["v_cmd"]
    vc = max(tgt, vc - (a_brake if brk else a_env) * dtc) if vc > tgt else min(tgt, vc + a_rec * dtc)
    onset = bool(brk and (not st["brk"]))
    st.update({"v_cmd": vc, "t_cmd": t, "brk": brk})
    return (st, onset)
