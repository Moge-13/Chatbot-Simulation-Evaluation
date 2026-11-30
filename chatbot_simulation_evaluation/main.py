import os
from evaluation.evaluator import ChatbotEvaluator
from dotenv import load_dotenv

load_dotenv()

def run_single_chatgpt_test():
    """
    Run just ONE ChatGPT conversation test
    """
    print("🚀 Testing ChatGPT System - Single Conversation")
    print("="*50)
    
    # Check API key
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ Error: OPENAI_API_KEY not found")
        return
    
    print(f"✅ API Key: {os.getenv('OPENAI_API_KEY')[:10]}...")
    
    try:
        # Initialize evaluator
        evaluator = ChatbotEvaluator(domain="healthcare", use_chatgpt=True)
        
        # Run ONLY 1 conversation
        results, metrics = evaluator.run_evaluation(conversation_count=1)
        
        print("✅ Test completed successfully!")
        if results:
            print(f"📊 Results: {len(results)} conversation completed")
            print(f"Success Rate: {metrics.get('success_rate', 'N/A'):.1f}%")
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    run_single_chatgpt_test()  # This runs ONLY 1 conversation
