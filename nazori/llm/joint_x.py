"""train_joint.py を、手本を正解（G）にして、候補が出なかった文を除いて使う（R3_G・R4_G と同じ条件にそろえるため）。決め方は results/joint/決め方_J2.md。 python joint_x.py <train_joint.py の引数>。2026-12-17"""
import distill as D, train_joint
t0, load = D.targets, D.load_items
D.targets = lambda r, big, arm: t0(r, big, "G" if arm == "T" else arm)
D.load_items = lambda d, names="part*.pkl": [r for r in load(d, names) if r["n_beam"]]
if __name__ == "__main__": train_joint.main()
