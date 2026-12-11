"""Task 1: intruder detection by five LLMs through the OpenRouter API.

Each evaluation list is sent once per model (temperature 0.1, at most 150
tokens). A judgement counts as correct when the intruder string occurs in the
model's response. Requires OPENROUTER_API_KEY. Writes results/intruder/llm_judgements.json.

    OPENROUTER_API_KEY=... python -m experiments.intruder.llm_judges
"""

import json
import os
import re
import time
from typing import Any, Dict, List

import pandas as pd
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class IntruderDetectionTest:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://openrouter.ai/api/v1/chat/completions"
        self.headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        
    def load_data(self, excel_file: str, sheet_name: str = None) -> pd.DataFrame:
        """Load data from Excel file"""
        try:
            # If sheet_name is None, pd.read_excel returns a dict of all sheets
            data = pd.read_excel(excel_file, sheet_name=sheet_name)
            data = data[data['phase'] == 1]
            data.columns = ['model', 'query', 'answer', 'phase']
     
            if isinstance(data, dict):
                # Multiple sheets found, use the first one or let user choose
                sheet_names = list(data.keys())
                print(f"Multiple sheets found: {sheet_names}")
                
                if sheet_name is None:
                    # Use the first sheet by default
                    df = data[sheet_names[0]]
                    print(f"Using first sheet: '{sheet_names[0]}'")
                else:
                    df = data[sheet_name]
                    print(f"Using specified sheet: '{sheet_name}'")
            else:
                # Single sheet or specific sheet was requested
                df = data
            
            print(f"Loaded {len(df)} test cases from {excel_file}")
            print(f"Columns available: {list(df.columns)}")
            return df
            
        except Exception as e:
            print(f"Error loading Excel file: {e}")
            return None
    
    def parse_word_list(self, word_list_str: str) -> List[str]:
        """Parse word list from string format like "['word1', 'word2', ...]" """
        # Remove brackets and split by comma, then clean each word
        cleaned = word_list_str.strip("[]")
        words = [word.strip().strip("'\"") for word in cleaned.split(",")]
        return [word for word in words if word]  # Remove empty strings
        
    def create_prompt(self, word_list: List[str]) -> str:
        """Create a prompt for intruder detection"""
        words_str = ", ".join([f"'{word}'" for word in word_list])
        return f"""You are given a list of words. One word doesn't belong with the others (the "intruder"). 
Identify which word is the intruder.

Words: {words_str}

Return ONLY the intruder word, nothing else."""

    def extract_predicted_intruder(self, response: str) -> str:
        """Extract the predicted intruder word from model response"""
        lines = response.strip().split('\n')
        first_line = lines[0].strip()
        
        # Try to extract just the word (remove punctuation, quotes, etc.)
        predicted = re.sub(r'[^\w\s]', '', first_line).strip().split()[0] if first_line else ""
        return predicted.lower()

    def calculate_accuracy(self, response: str, actual: str) -> bool:
        """Check if the correct intruder word is contained in the response"""
        response_lower = response.lower().strip()
        actual_lower = actual.lower().strip()
        return actual_lower in response_lower

    def test_model(self, model: str, word_list: List[str]) -> Dict[str, Any]:
        """Test a single model with one word list"""
        prompt = self.create_prompt(word_list)
        
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.1,
            "max_tokens": 150
        }
        
        try:
            response = requests.post(self.base_url, headers=self.headers, json=payload)
            response.raise_for_status()
            
            result = response.json()
            content = result['choices'][0]['message']['content'].strip()
            
            return {
                "model": model,
                "response": content,
                "success": True,
                "tokens_used": result.get('usage', {}).get('total_tokens', 0)
            }
            
        except Exception as e:
            return {
                "model": model,
                "response": f"Error: {str(e)}",
                "success": False,
                "tokens_used": 0
            }

    def run_test_suite(self, models: List[str], df: pd.DataFrame, 
                      word_list_column: str, answer_column: str, delay: float = 1.0) -> List[Dict]:
        """Run intruder detection tests and calculate accuracy"""
        results = []
        
        for index, row in df.iterrows():
            word_list_str = str(row[word_list_column])
            actual_intruder = str(row[answer_column]).lower().strip()
            word_list = self.parse_word_list(word_list_str)
            
            print(f"\nTesting case {index+1}: {word_list}")
            print(f"Expected intruder: {actual_intruder}")
            
            for model in models:
                print(f"  Testing {model}...")
                result = self.test_model(model, word_list)
                
                if result['success']:
                    is_correct = self.calculate_accuracy(result['response'], actual_intruder)
                    
                    result.update({
                        'test_case_index': index,
                        'word_list': word_list,
                        'actual_intruder': actual_intruder,
                        'full_response': result['response'],
                        'is_correct': is_correct
                    })
                    
                    print(f"    Response: '{result['response'].strip()}'")
                    print(f"    Expected: '{actual_intruder}', Correct: {is_correct}")
                else:
                    print(f"    ERROR: {result['response']}")
                    result.update({
                        'test_case_index': index,
                        'word_list': word_list,
                        'actual_intruder': actual_intruder,
                        'full_response': '',
                        'is_correct': False
                    })
                
                results.append(result)
                time.sleep(delay)
        
        return results
    
    def calculate_model_accuracy(self, results: List[Dict]) -> Dict[str, Dict]:
        """Calculate accuracy statistics for each model"""
        model_stats = {}
        
        for model in set(r['model'] for r in results):
            model_results = [r for r in results if r['model'] == model and r['success']]
            
            if model_results:
                correct_count = sum(1 for r in model_results if r['is_correct'])
                total_count = len(model_results)
                accuracy = correct_count / total_count if total_count > 0 else 0
                
                model_stats[model] = {
                    'correct': correct_count,
                    'total': total_count,
                    'accuracy': accuracy,
                    'total_tokens': sum(r['tokens_used'] for r in model_results)
                }
        
        return model_stats
    
    def save_results(self, results: List[Dict], model_stats: Dict[str, Dict], 
                    filename: str = "intruder_test_results.json"):
        """Save results and statistics to JSON file"""
        output_data = {
            'detailed_results': results,
            'model_statistics': model_stats,
            'test_summary': {
                'total_test_cases': len(set(r['test_case_index'] for r in results if 'test_case_index' in r)),
                'models_tested': list(model_stats.keys())
            }
        }
        
        with open(filename, 'w') as f:
            json.dump(output_data, f, indent=2)
        print(f"Results saved to {filename}")


MODELS = [
    "openai/gpt-4o",
    "anthropic/claude-3.5-sonnet",
    "google/gemini-pro-1.5",
    "meta-llama/llama-3.1-70b-instruct",
    "mistralai/mistral-7b-instruct",
]


def main():
    tester = IntruderDetectionTest(os.environ["OPENROUTER_API_KEY"])
    df = tester.load_data(os.path.join(ROOT, "data", "intruder", "evaluation_lists.csv"))
    results = tester.run_test_suite(MODELS, df, "list", "intruder", delay=1.5)
    model_stats = tester.calculate_model_accuracy(results)
    tester.save_results(results, model_stats, os.path.join(ROOT, "results", "intruder", "llm_judgements.json"))
    for model, stats in model_stats.items():
        print(f"{model}: {stats['accuracy']:.2%} ({stats['correct']}/{stats['total']})")


if __name__ == "__main__":
    main()
