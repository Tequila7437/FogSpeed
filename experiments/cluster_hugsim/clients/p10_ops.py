def gov4_init(v, t, see_n):
    return {
        "v_cmd": max(v, 0.0),
        "t_cmd": t,
        "win": [],
        "t_seen": None,
        "brk": False,
        "latched": False,
        "n": see_n,
    }
