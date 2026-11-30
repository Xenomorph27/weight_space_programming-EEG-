T_START = time.time()
GROUPS_RUN = [g for g in range(len(GROUPS)) if RUN_GROUPS == "all" or str(g) in RUN_GROUPS.split(",")]
MAX_PEOPLE = int(os.environ.get("EEG_MAX_PEOPLE", 10 ** 6))   # testing only: stop after this many people
print(f"Groups run here: {GROUPS_RUN}", flush=True)


def load_saved(name, names):
    """A file saved by an earlier run, if it was made with the same settings and pretraining people."""
    path = find_input(name)
    if path is None:
        return None, None
    z = torch.load(path, map_location=DEV, weights_only=False)
    return (z, path) if z.get("cfg") == CFG_KEY and z.get("corpus") == names else (None, None)


# people finished in earlier runs (this output folder, or outputs under INPUT): keep their scores, skip them
DONE = set()
for f in sorted(glob.glob(f"{OUT}/done_*.txt") + glob.glob(f"{INPUT}/**/done_*.txt", recursive=True)):
    subj = os.path.basename(f)[5:-4]
    if not open(f).read().strip().startswith("v4-large") or subj in DONE:
        continue
    DONE.add(subj)
    folder = os.path.dirname(f)
    rf = os.path.join(folder, "results.csv")
    if os.path.exists(rf):
        old = pd.read_csv(rf)
        RESULTS.extend(old[old.subject == subj].to_dict("records"))
    pf = os.path.join(folder, f"probs_{subj}.npz")
    if os.path.exists(pf):
        z = np.load(pf)
        for k in z.files:
            if "|" in k:
                PROBS[(subj, *k.split("|"))] = z[k]
        if os.path.abspath(folder) != os.path.abspath(OUT):
            subprocess.run(["cp", pf, OUT])
            subprocess.run(["cp", f, OUT])
if DONE:
    print(f"Already finished in earlier runs, skipped here: {sorted(DONE)}", flush=True)
    pd.DataFrame(RESULTS).to_csv(f"{OUT}/results.csv", index=False)

times, stopped = [], False
for g in GROUPS_RUN:
    grp = GROUPS[g]
    todo = [d for d in grp if d["subj"] not in DONE]
    if not todo or stopped:
        continue
    corpus = [d for d in DATA if all(d is not t for t in grp)]
    names = [d["subj"] for d in corpus]
    print(f"\ngroup {g}: test people {[d['subj'] for d in grp]}; JEPA pretrained on {names}", flush=True)

    saved, path = load_saved(f"jepa_full_g{g}.pt", names)
    if saved is not None:
        jepa_state = saved["state"]
        print(f"group {g}: reusing the pretrained JEPA from {path}", flush=True)
    else:
        t0 = time.time()
        jepa_state = pretrain(corpus, g)
        print(f"group {g}: pretraining on {len(corpus)} people done in {(time.time() - t0) / 60:.1f} min", flush=True)
    if path != f"{OUT}/jepa_full_g{g}.pt":   # keep a copy in this output, so it is complete on its own
        torch.save(dict(cfg=CFG_KEY, corpus=names, state=jepa_state), f"{OUT}/jepa_full_g{g}.pt")
    bb_pre = {k[4:]: v for k, v in jepa_state.items() if k.startswith("ctx.")}
    torch.save(bb_pre, f"{OUT}/jepa_backbone_g{g}.pt")

    saved, path = load_saved(f"msup_g{g}.pt", names)
    if saved is not None:
        model_a = new_classifier(bb_pre, cov=True, n_subj=len(corpus), C=corpus[0]["X"].shape[1])
        model_a.load_state_dict(saved["state"])
        model_a.refs = torch.stack([person_ref(d["X"]) for d in corpus])
        print(f"group {g}: reusing the multi-subject model from {path}", flush=True)
    else:
        model_a = multi_subject(bb_pre, corpus, g)
    if path != f"{OUT}/msup_g{g}.pt":
        torch.save(dict(cfg=CFG_KEY, corpus=names, state=model_a.state_dict()), f"{OUT}/msup_g{g}.pt")

    for d in todo:
        used, need = (time.time() - T_SESSION) / 3600, (max(times) if times else FIRST_PERSON_H)
        if used + need > BUDGET_H or len(times) >= MAX_PEOPLE:
            print(f"Stopping: {used:.1f} h used (budget {BUDGET_H} h) or the people limit was reached.", flush=True)
            stopped = True
            break
        t1 = time.time()
        with guard(f"person {d['subj']}"):
            run_person(d, g, bb_pre, model_a)
            DONE.add(d["subj"])
        times.append((time.time() - t1) / 3600)
        print(f"  {d['subj']} done in {60 * times[-1]:.0f} min, total {(time.time() - T_START) / 60:.0f} min", flush=True)
    del jepa_state, bb_pre, model_a
    if DEV == "cuda":
        torch.cuda.empty_cache()

LEFT = [d["subj"] for g in GROUPS_RUN for d in GROUPS[g] if d["subj"] not in DONE]
if LEFT:
    print(f"\nNOT FINISHED. Still to run: {LEFT}. Run again (same output folder, or with this output under INPUT): "
          f"it continues from here.", flush=True)
else:
    print(f"\nCOMPLETE: all people in groups {GROUPS_RUN} done.", flush=True)

