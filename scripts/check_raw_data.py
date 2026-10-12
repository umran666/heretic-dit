import glob
for f in glob.glob("results/**/*.json", recursive=True):
    with open(f, "r", encoding="utf-8", errors="ignore") as fp:
        txt = fp.read()
    if '"raw"' in txt or '"raw_values"' in txt or '"scores"' in txt or '"per_sample"' in txt:
        print(f, "has per-sample data")
