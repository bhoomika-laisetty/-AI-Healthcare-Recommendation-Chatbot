"""
Test script for AI Medical Assistant chatbot
Tests various scenarios to verify Groq API integration and comprehensive responses
"""

import requests
import json

BASE_URL = "http://127.0.0.1:8000"

def test_chatbot(message, description):
    """Send a test message and display the response"""
    print(f"\n{'='*80}")
    print(f"TEST: {description}")
    print(f"{'='*80}")
    print(f"User: {message}\n")
    
    try:
        response = requests.post(
            f"{BASE_URL}/api/chat",
            json={
                "message": message,
                "intent_model": "bart_mnli",
                "entity_model": "kb_matcher"
            },
            timeout=30
        )
        
        if response.status_code == 200:
            data = response.json()
            
            print(f"Intent: {data['intent']['name']} (score: {data['intent']['score']:.3f})")
            print(f"Response Source: {data.get('response_source', 'unknown')}")
            
            if data['entities']['symptoms']:
                print(f"Symptoms detected: {', '.join(data['entities']['symptoms'])}")
            if data['entities']['diseases']:
                print(f"Diseases detected: {', '.join(data['entities']['diseases'])}")
            if data['entities']['medicines']:
                print(f"Medicines detected: {', '.join(data['entities']['medicines'])}")
            
            print(f"\n--- AI Response ---")
            print(data['response'])
            print(f"\n--- Disclaimer ---")
            print(data['disclaimer'])
            
            return True
        else:
            print(f"ERROR: {response.status_code}")
            print(response.text)
            return False
            
    except Exception as e:
        print(f"ERROR: {str(e)}")
        return False

def main():
    print("="*80)
    print("AI MEDICAL ASSISTANT - COMPREHENSIVE TEST SUITE")
    print("="*80)
    
    tests = [
        ("I have fever and headache for 2 days", "Symptom Check - Fever & Headache"),
        ("Tell me about Paracetamol", "Medicine Info - Paracetamol"),
        ("What is diabetes?", "Disease Info - Diabetes"),
        ("I have cough and sore throat", "Symptom Check - Cough & Sore Throat"),
        ("I have chest pain and difficulty breathing", "Emergency - Chest Pain"),
        ("Can I take Dolo 650 for fever?", "Medicine Query with Symptom"),
        ("Give me wellness tips for better sleep", "General Health - Wellness"),
        ("I have stomach pain and nausea", "Symptom Check - Gastric Issues"),
    ]
    
    results = []
    for message, description in tests:
        success = test_chatbot(message, description)
        results.append((description, success))
        input("\nPress Enter to continue to next test...")
    
    print(f"\n{'='*80}")
    print("TEST SUMMARY")
    print(f"{'='*80}")
    for desc, success in results:
        status = "✓ PASS" if success else "✗ FAIL"
        print(f"{status}: {desc}")
    
    total = len(results)
    passed = sum(1 for _, success in results if success)
    print(f"\nTotal: {passed}/{total} tests passed")

if __name__ == "__main__":
    main()
