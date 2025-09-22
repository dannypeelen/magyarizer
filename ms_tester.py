from datasets import load_dataset
from morphscore import MorphScore
from morphscore_v1 import get_morphscore
from transformers import AutoTokenizer
from magyarizer import Magyarizer

# Login using e.g. `huggingface-cli login` to access this dataset
# ds = load_dataset("catherinearnett/morphscore")
tokenizer = AutoTokenizer.from_pretrained('google/gemma-2-2b')
magyarizer = Magyarizer()
scorer = MorphScore(language_subset=['hun_latn'],
                    by_split=False,
                    freq_scale=True,
                    exclude_single_tok=False)

result, df = scorer.eval(magyarizer, return_df=True)

# result = get_morphscore('hun_latn', tokenizer)

print(result)
print(df)
