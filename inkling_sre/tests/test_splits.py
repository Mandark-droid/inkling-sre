from inkling_sre.splits import split_rcaeval


def make_cases():
    cases = []
    for system in ("ob", "ss", "tt"):
        for svc in ("a", "b", "c", "d", "e", "f"):
            for fault in ("cpu", "mem"):
                for suite in ("re1", "re2"):
                    for rep in (1, 2, 3):
                        cases.append(
                            {
                                "case": f"{suite}{system}_{svc}_{fault}_{rep}",
                                "system": system,
                                "root_cause_service": svc,
                                "fault": fault,
                            }
                        )
    return cases


def test_heldout_system_never_in_train():
    s = split_rcaeval(make_cases())
    assert not any("tt_" in c for c in s["train"] + s["eval_in_dist"])
    assert s["eval_heldout_system"] and all("tt_" in c for c in s["eval_heldout_system"])


def test_groups_do_not_straddle():
    s = split_rcaeval(make_cases())
    key = lambda c: c[3:]  # drop the suite prefix: system_service_fault_rep
    group = lambda c: key(c).rsplit("_", 1)[0]
    assert not {group(c) for c in s["train"]} & {group(c) for c in s["eval_in_dist"]}


def test_every_case_assigned_once():
    cases = make_cases()
    s = split_rcaeval(cases)
    parts = s["train"] + s["eval_in_dist"] + s["eval_heldout_system"] + s["unused_heldout_system"]
    assert sorted(parts) == sorted(c["case"] for c in cases)


def test_each_system_fault_keeps_training_groups():
    s = split_rcaeval(make_cases())
    for system in ("ob", "ss"):
        for fault in ("cpu", "mem"):
            assert any(f"{system}_" in c and f"_{fault}_" in c for c in s["train"])


def test_deterministic():
    assert split_rcaeval(make_cases()) == split_rcaeval(make_cases())
