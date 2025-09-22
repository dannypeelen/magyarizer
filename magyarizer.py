import unicodedata
import json
from collections import Counter
import matplotlib.pyplot as plt
from transformers import PreTrainedTokenizer

class Magyarizer(PreTrainedTokenizer):

    def __init__(self, unk_token="<unk>", pad_token="<pad>", **kwargs):
        super().__init__(unk_token=unk_token, pad_token=pad_token, **kwargs)
        self.merges = {}
        self.pattern = ""
        self.special_tokens = self._init_hungarian_tokens()
        self.vocab = self.get_vocab()

    def _init_hungarian_tokens(self):
        """Initialize Hungarian-specific special tokens"""
        return {
            "<s>": 256,      # Start of sentence
            "</s>": 257,     # End of sentence
            "<unk>": 258,    # Unknown token
            "<pad>": 259,    # Padding token
            "<mask>": 260,   # Masking token for MLM
            # Hungarian-specific tokens
            "<h>": 261,      # Hungarian text marker
            "<e>": 262,      # English text marker
            "<num>": 263,    # Number marker
            "<punct>": 264,  # Punctuation marker
            "<space>": 265,  # Space marker
            "<|end_of_text|>": 266 #end of text
        }

    @classmethod
    def load(cls, file_name):
        """Load a trained model from file"""
        assert file_name.endswith(".model")
        instance = cls()
        
        with open(file_name, "r", encoding="utf-8") as f:
            version = f.readline().strip()
            assert version == "magyarizer version: 1"

            instance.pattern = f.readline().strip()
            num_special = int(f.readline().strip())

            for _ in range(num_special):
                special, special_idx = f.readline().strip().split()
                instance.special_tokens[special] = int(special_idx)

            idx = 256 + len(instance.special_tokens)
            for line in f:
                idx1, idx2 = map(int, line.split())
                instance.merges[(idx1, idx2)] = idx
                idx += 1

        instance.vocab = instance.get_vocab()
        return instance

    def save(self, file_pfx):
        """Save the trained model and vocabulary"""
        file_name = file_pfx + ".model"

        with open(file_name, "w", encoding="utf-8") as f:
            f.write("magyarizer version: 1\n")
            f.write(self.pattern + "\n")
            f.write(str(len(self.special_tokens)) + "\n")

            for special, idx in self.special_tokens.items():
                f.write(f"{special} {idx}\n")

            for idx1, idx2 in self.merges:
                f.write(f"{idx1} {idx2}\n")

        vocab_file = file_pfx + ".vocab"
        inverted_merges = {idx: pair for pair, idx in self.merges.items()}

        with open(vocab_file, "w", encoding="utf-8") as f:
            for idx, token in self.vocab.items():
                s = self._render_token(token)
                if idx in inverted_merges:
                    idx0, idx1 = inverted_merges[idx]
                    s0 = self._render_token(self.vocab[idx0])
                    s1 = self._render_token(self.vocab[idx1])
                    f.write(f"[{s0}][{s1}] -> [{s}] {idx}\n")
                else:
                    f.write(f"[{s}] {idx}\n")

        print(f"Saved model to {file_name}")
        print(f"Saved vocab to {vocab_file}")

    def train(self, file_path, vocab_size, verbose=False):
        """Train the tokenizer on text from a file"""
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read()
        except FileNotFoundError:
            print(f"Training file not found: {file_path}")
            return None
        
        # Initialize with byte-level vocabulary
        tokens = list(text.encode("utf-8"))
        vocab = {idx: bytes([idx]) for idx in range(256)}
        merges = {}
        idx = 256 + len(self.special_tokens)
        
        # Add special tokens to vocab
        for special, special_idx in self.special_tokens.items():
            vocab[special_idx] = special.encode("utf-8")
        
        # BPE training loop
        while len(vocab) < vocab_size:
            stats = self._get_stats(tokens)
            if not stats:
                break
                
            pair = max(stats, key=stats.get)
            new_token = vocab[pair[0]] + vocab[pair[1]]
            vocab[idx] = new_token
            merges[pair] = idx
            
            tokens = self._merge(tokens, pair, idx)
            idx += 1
        
        # Update instance variables
        self.merges = merges
        self.vocab = vocab
        
        if verbose:
            print(f"Training complete. Vocab size: {len(vocab)}, Merges: {len(merges)}")
        
        return vocab

    def encode(self, text):
        """Encode text to token IDs"""
        text = self._preprocess_hungarian(text)
        tokens = list(text.encode("utf-8"))

        while len(tokens) >= 2:
            stats = self._get_stats(tokens)
            pair = min(stats, key=lambda p: self.merges.get(p, float('inf')))
            if pair not in self.merges:
                break
            idx = self.merges[pair]
            tokens = self._merge(tokens, pair, idx)
        return tokens

    def decode(self, ids):
        """Decode token IDs back to text"""
        tokens = b"".join(self.vocab[idx] for idx in ids)
        return tokens.decode("utf-8", errors='replace')

    def test_tokenization(self, file_path, verbose=False):
        """Test tokenization on a separate file"""
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                text = f.read()
        except FileNotFoundError:
            print(f"Test file not found: {file_path}")
            return None
        
        encoded = self.encode(text)
        decoded = self.decode(encoded)
        
        original_bytes = len(text.encode('utf-8'))
        token_count = len(encoded)
        compression_ratio = token_count / original_bytes if original_bytes > 0 else 0
        
        hungarian_analysis = self.analyze_hungarian_patterns(text)
        
        results = {
            'file_path': file_path,
            'original_length': len(text),
            'original_bytes': original_bytes,
            'token_count': token_count,
            'compression_ratio': compression_ratio,
            'hungarian_analysis': hungarian_analysis,
            'perfect_reconstruction': text == decoded
        }
        
        if verbose:
            print(f"Test Results for {file_path}:")
            print(f"  Original: {len(text)} chars, {original_bytes} bytes")
            print(f"  Tokens: {token_count}")
            print(f"  Compression: {compression_ratio:.3f}")
            print(f"  Perfect reconstruction: {results['perfect_reconstruction']}")
            print(f"  Hungarian chars: {sum(hungarian_analysis['hungarian_char_freq'].values())}")
        
        return results

    def _preprocess_hungarian(self, text):
        """Normalize Hungarian text"""
        return unicodedata.normalize('NFC', text)

    def get_vocab(self):
        """Build vocabulary from merges"""
        vocab = {idx: bytes([idx]) for idx in range(256)}
        
        # Add special tokens
        for special, special_idx in self.special_tokens.items():
            vocab[special_idx] = special.encode("utf-8")
        
        # Add merged tokens
        for (p0, p1), idx in self.merges.items():
            vocab[idx] = vocab[p0] + vocab[p1]
        return vocab

    def _get_stats(self, ids):
        """Get frequency statistics for adjacent pairs"""
        counts = {}
        for pair in zip(ids, ids[1:]):
            counts[pair] = counts.get(pair, 0) + 1
        return counts

    def _merge(self, ids, pair, idx):
        """Merge adjacent pairs in token sequence"""
        new_ids = []
        i = 0
        while i < len(ids):
            if i < len(ids)-1 and ids[i] == pair[0] and ids[i+1] == pair[1]:
                new_ids.append(idx)
                i += 2
            else:
                new_ids.append(ids[i])
                i += 1
        return new_ids

    def analyze_hungarian_patterns(self, text):
        """Analyze Hungarian text patterns"""
        hungarian_chars = {'á', 'é', 'í', 'ó', 'ö', 'ő', 'ú', 'ü', 'ű'}
        char_counts = Counter(text.lower())
        hungarian_counts = {char: char_counts.get(char, 0) for char in hungarian_chars}
        
        words = text.split()
        word_lengths = [len(word) for word in words]
        
        return {
            'hungarian_char_freq': hungarian_counts,
            'avg_word_length': sum(word_lengths) / len(word_lengths) if word_lengths else 0,
            'total_words': len(words),
            'total_chars': len(text)
        }

    def visualize_vocab(self, top_n=50):
        """Visualize vocabulary distribution"""
        token_lengths = {idx: len(token) for idx, token in self.vocab.items()}
        top_tokens = sorted(token_lengths.items(), key=lambda x: x[1], reverse=True)[:top_n]
        
        plt.figure(figsize=(12, 6))
        indices, lengths = zip(*top_tokens)
        plt.bar(range(len(indices)), lengths)
        plt.xlabel('Token Index')
        plt.ylabel('Token Length (bytes)')
        plt.title(f'Top {top_n} Longest Tokens in Vocabulary')
        plt.xticks(range(len(indices)), [f'{idx}' for idx in indices], rotation=45)
        plt.tight_layout()
        plt.show()

    def save_analysis(self, file_prefix, analysis_data):
        """Save analysis results to JSON"""
        with open(f"{file_prefix}_analysis.json", "w", encoding="utf-8") as f:
            json.dump(analysis_data, f, ensure_ascii=False, indent=2)

    def _render_token(self, t: bytes) -> str:
        """Render token bytes as readable string"""
        s = t.decode('utf-8', errors='replace')
        chars = []
        for ch in s:
            if unicodedata.category(ch)[0] != "C":
                chars.append(ch)
            else:
                chars.append(f"\\u{ord(ch):04x}")
        return "".join(chars)
