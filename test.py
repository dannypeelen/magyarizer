#!/usr/bin/env python3
"""
Test suite for Magyarizer - Hungarian text tokenizer
Tests training, encoding/decoding, analysis, and visualization features
"""

import os
import unittest
from magyarizer import Magyarizer

class TestMagyarizer(unittest.TestCase):
    
    def setUp(self):
        """Set up test fixtures before each test method"""
        self.magyarizer = Magyarizer()
        
        # Use the actual szoveg.txt file
        self.test_file = "szoveg.txt"
        
        # Check if szoveg.txt exists
        if not os.path.exists(self.test_file):
            self.skipTest(f"Test file {self.test_file} not found. Please ensure szoveg.txt exists in the current directory.")
        
        # Read sample text for testing
        with open(self.test_file, 'r', encoding='utf-8') as f:
            self.sample_text = f.read()
        
        # Create a smaller test file for some tests
        self.small_test_file = "small_test.txt"
        small_text = self.sample_text[:1000] if len(self.sample_text) > 1000 else self.sample_text
        with open(self.small_test_file, 'w', encoding='utf-8') as f:
            f.write(small_text)
        
    def tearDown(self):
        """Clean up after each test method"""
        # Remove small test file
        if os.path.exists(self.small_test_file):
            os.unlink(self.small_test_file)
        
        # Remove any saved model files
        for ext in ['.model', '.vocab', '_analysis.json']:
            if os.path.exists(f"test_model{ext}"):
                os.unlink(f"test_model{ext}")

    def test_initialization(self):
        """Test Magyarizer initialization"""
        self.assertIsNotNone(self.magyarizer)
        self.assertEqual(len(self.magyarizer.special_tokens), 11)
        self.assertIn("<h>", self.magyarizer.special_tokens)
        self.assertIn("<|end_of_text|>", self.magyarizer.special_tokens)

    def test_hungarian_tokens(self):
        """Test Hungarian-specific special tokens"""
        hungarian_tokens = self.magyarizer.special_tokens
        expected_tokens = ["<s>", "</s>", "<unk>", "<pad>", "<mask>", 
                          "<h>", "<e>", "<num>", "<punct>", "<space>", "<|end_of_text|>"]
        
        for token in expected_tokens:
            self.assertIn(token, hungarian_tokens)

    def test_train_method(self):
        """Test training method with szoveg.txt"""
        vocab_size = 300
        result = self.magyarizer.train(self.small_test_file, vocab_size, verbose=False)
        
        self.assertIsNotNone(result)
        self.assertLessEqual(len(result), vocab_size)
        self.assertGreater(len(self.magyarizer.merges), 0)
        self.assertEqual(len(self.magyarizer.vocab), len(result))

    def test_encode_decode_roundtrip(self):
        """Test that encode followed by decode returns original text"""
        # Train first
        self.magyarizer.train(self.small_test_file, 300, verbose=False)
        
        # Test roundtrip with Hungarian text
        test_text = "Szia! Hogy vagy?"
        encoded = self.magyarizer.encode(test_text)
        decoded = self.magyarizer.decode(encoded)
        
        self.assertEqual(test_text, decoded)

    def test_tokenization_metrics(self):
        """Test tokenization metrics and analysis"""
        # Train the tokenizer
        self.magyarizer.train(self.small_test_file, 300, verbose=False)
        
        # Test tokenization
        results = self.magyarizer.test_tokenization(self.small_test_file, verbose=False)
        
        self.assertIsNotNone(results)
        self.assertIn('compression_ratio', results)
        self.assertIn('token_count', results)
        self.assertIn('perfect_reconstruction', results)
        self.assertIn('hungarian_analysis', results)
        
        # Check that compression ratio is reasonable
        self.assertGreater(results['compression_ratio'], 0)
        self.assertLessEqual(results['compression_ratio'], 1)

    def test_hungarian_pattern_analysis(self):
        """Test Hungarian pattern analysis on szoveg.txt"""
        analysis = self.magyarizer.analyze_hungarian_patterns(self.sample_text)
        
        self.assertIn('hungarian_char_freq', analysis)
        self.assertIn('avg_word_length', analysis)
        self.assertIn('total_words', analysis)
        self.assertIn('total_chars', analysis)
        
        # Check Hungarian character detection
        hungarian_chars = analysis['hungarian_char_freq']
        self.assertGreater(sum(hungarian_chars.values()), 0)
        
        # Print analysis for verification
        print(f"\nHungarian Text Analysis:")
        print(f"  Total characters: {analysis['total_chars']:,}")
        print(f"  Total words: {analysis['total_words']:,}")
        print(f"  Average word length: {analysis['avg_word_length']:.2f}")
        print(f"  Hungarian characters found: {sum(hungarian_chars.values())}")

    def test_save_load_model(self):
        """Test saving and loading models"""
        # Train and save
        self.magyarizer.train(self.small_test_file, 300, verbose=False)
        
        # Get actual vocabulary size after training
        actual_vocab_size = len(self.magyarizer.vocab)
        actual_merges_size = len(self.magyarizer.merges)
        
        print(f"  Training achieved: {actual_vocab_size} vocab, {actual_merges_size} merges")
        
        self.magyarizer.save("test_model")
        
        # Check files were created
        self.assertTrue(os.path.exists("test_model.model"))
        self.assertTrue(os.path.exists("test_model.vocab"))
        
        # Load the model
        loaded_magyarizer = Magyarizer.load("test_model.model")
        
        # Verify loaded model has same properties
        self.assertEqual(actual_merges_size, len(loaded_magyarizer.merges))
        self.assertEqual(actual_vocab_size, len(loaded_magyarizer.vocab))
        
        # Test that the loaded model can encode/decode the same way
        test_text = "Szia! Hogy vagy?"
        original_encoded = self.magyarizer.encode(test_text)
        loaded_encoded = loaded_magyarizer.encode(test_text)
        
        self.assertEqual(original_encoded, loaded_encoded)

    def test_error_handling(self):
        """Test error handling for file operations"""
        # Test training with non-existent file
        result = self.magyarizer.train("nonexistent_file.txt", 300)
        self.assertIsNone(result)
        
        # Test tokenization with non-existent file
        result = self.magyarizer.test_tokenization("nonexistent_file.txt")
        self.assertIsNone(result)

    def test_vocabulary_building(self):
        """Test vocabulary building process"""
        initial_vocab_size = len(self.magyarizer.vocab)
        
        # Train to increase vocabulary
        self.magyarizer.train(self.small_test_file, 400, verbose=False)
        final_vocab_size = len(self.magyarizer.vocab)
        
        # Vocabulary should have grown
        self.assertGreater(final_vocab_size, initial_vocab_size)
        
        # Check that merges were created
        self.assertGreater(len(self.magyarizer.merges), 0)

    def test_full_szoveg_txt_processing(self):
        """Test full processing of szoveg.txt"""
        print(f"\nProcessing full {self.test_file}...")
        print(f"File size: {len(self.sample_text):,} characters")
        
        # Train on full file
        vocab_size = 500
        result = self.magyarizer.train(self.test_file, vocab_size, verbose=True)
        
        self.assertIsNotNone(result)
        self.assertLessEqual(len(result), vocab_size)
        
        # Test tokenization on full file
        results = self.magyarizer.test_tokenization(self.test_file, verbose=True)
        
        self.assertIsNotNone(results)
        print(f"\nFull file tokenization results:")
        print(f"  Original: {results['original_length']:,} chars, {results['original_bytes']:,} bytes")
        print(f"  Tokens: {results['token_count']:,}")
        print(f"  Compression: {results['compression_ratio']:.3f}")
        print(f"  Perfect reconstruction: {results['perfect_reconstruction']}")

def run_performance_test():
    """Run a performance test with szoveg.txt"""
    print("\n" + "="*50)
    print("PERFORMANCE TEST WITH SZOVEG.TXT")
    print("="*50)
    
    if not os.path.exists("szoveg.txt"):
        print("szoveg.txt not found. Skipping performance test.")
        return
    
    magyarizer = Magyarizer()
    
    # Read szoveg.txt
    with open("szoveg.txt", 'r', encoding='utf-8') as f:
        text = f.read()
    
    print(f"Training on {len(text):,} characters from szoveg.txt...")
    magyarizer.train("szoveg.txt", 500, verbose=True)
    
    print(f"\nTesting tokenization...")
    results = magyarizer.test_tokenization("szoveg.txt", verbose=True)
    
    print(f"\nPerformance Summary:")
    print(f"  Text size: {results['original_length']:,} characters")
    print(f"  Token count: {results['token_count']:,}")
    print(f"  Compression ratio: {results['compression_ratio']:.3f}")
    print(f"  Perfect reconstruction: {results['perfect_reconstruction']}")
    
    # Test visualization
    print(f"\nGenerating vocabulary visualization...")
    try:
        magyarizer.visualize_vocab(top_n=30)
        print("Vocabulary visualization completed.")
    except Exception as e:
        print(f"Visualization failed: {e}")

if __name__ == "__main__":
    # Check if szoveg.txt exists
    if not os.path.exists("szoveg.txt"):
        print("ERROR: szoveg.txt not found in current directory!")
        print("Please ensure szoveg.txt exists before running tests.")
        exit(1)
    
    # Run unit tests
    print("Running Magyarizer unit tests with szoveg.txt...")
    unittest.main(verbosity=2, exit=False)
    
    # Run performance test
    run_performance_test()





