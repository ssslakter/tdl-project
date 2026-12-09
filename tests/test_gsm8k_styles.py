from tdl_project.data.assemble import sample_train
from tdl_project.data.gsm8k import EVAL_PROMPTS, PROMPTS


def test_prompts_share_steps_and_differ_in_explanation() -> None:
    question = "How many?"
    concise = PROMPTS["concise"].format(question=question)
    verbose = PROMPTS["verbose"].format(question=question)

    shared = "Show every arithmetic step, in order. Do not skip or merge steps."
    assert shared in concise
    assert shared in verbose
    assert "only the arithmetic" in concise
    assert "no words of explanation" in concise
    assert "explain what the numbers mean" in verbose
    assert concise.endswith(question)
    assert verbose.endswith(question)
    assert "only the arithmetic" in EVAL_PROMPTS["concise"]
    assert "explain what each number means" in EVAL_PROMPTS["verbose"]


def test_style_rate_counts_concise_solutions() -> None:
    def row(band: str, index: int) -> dict[str, object]:
        return {
            "id": f"{band}-{index}",
            "band": band,
            "question": "q",
            "gsm_answer": "<<1+1=2>>2\n#### 2",
            "concise": "2",
            "verbose": "one plus one is 2",
        }

    rows = [row("easy", i) for i in range(20)] + [row("hard", i) for i in range(20)]
    train = sample_train(rows, 20, 20, easy_concise=0.95, hard_concise=0.05, seed=1)
    easy = [item["style"] for item in train if item["band"] == "easy"]
    hard = [item["style"] for item in train if item["band"] == "hard"]
    assert easy.count("concise") == 19
    assert hard.count("concise") == 1
    assert set(easy) <= {"concise", "verbose"}
    assert sample_train(rows, 20, 20, 0.95, 0.05, seed=1) == train


if __name__ == "__main__":
    test_prompts_share_steps_and_differ_in_explanation()
    test_style_rate_counts_concise_solutions()
    print("ok")
