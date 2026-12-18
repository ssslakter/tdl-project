from transfer import Study

if __name__ == "__main__":
    study = Study()
    for schedule in ("window", "window-fa"):
        for method in ("mixed", "direct", "entk"):
            study.run("emotion", "agree", 80, method, schedule=schedule)
    print("window complete")
