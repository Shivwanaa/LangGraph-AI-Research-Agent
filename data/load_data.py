from datasets import load_dataset
def get_dataset():
    return load_dataset(
        "jamescalam/ai-arxiv2-semantic-chunks",
        split="train"
    )