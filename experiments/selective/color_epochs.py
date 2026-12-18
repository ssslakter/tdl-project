from transfer import Study


if __name__ == "__main__":
    study = Study()

    for seed in range(3):
        for method in ("clean", "mixed", "direct", "entk"):
            rate = 0 if method == "clean" else 80
            study.run("emotion", "color", rate, method, seed, steps=60)

    print("color complete")
