import gradio as gr
import json
import os
from pathlib import Path

def load_conversation(conv_id):
    try:
        file_path = f"data/conversations/conversation_{conv_id}.json"
        if os.path.exists(file_path):
            with open(file_path, 'r') as f:
                return json.load(f)
        return []
    except Exception as e:
        return [{"error": f"Failed to load conversation: {e}"}]

def format_conversation(conv_data):
    if not conv_data:
        return "No conversation data found."
    
    formatted = ""
    for entry in conv_data:
        if "error" in entry:
            return entry["error"]
        
        speaker = entry.get("speaker", "unknown")
        message = entry.get("message", "")
        timestamp = entry.get("timestamp", "")
        
        formatted += f"**{speaker.upper()}**: {message}\n"
        formatted += f"*{timestamp}*\n\n"
    
    return formatted

def launch_dashboard(conversation_ids, metrics=None):
    print("🚀 Launching Enhanced Gradio dashboard...")
    
    with gr.Blocks(title="Chatbot Simulation Evaluation") as demo:
        gr.Markdown("# 🤖 Chatbot Simulation Evaluation Dashboard")
        
        with gr.Tab("📊 Summary"):
            gr.Markdown(f"### Simulation Summary")
            gr.Markdown(f"**Total Conversations**: {len(conversation_ids)}")
            gr.Markdown(f"**Conversation IDs**: {', '.join(conversation_ids)}")

            if metrics:
                gr.Markdown(f"**Successful Conversations:** {metrics.get('successful_conversations', '?')}")
                gr.Markdown(f"**Failed Conversations:** {metrics.get('failed_conversations', '?')}")
                gr.Markdown(f"**Average Response Time:** {metrics.get('average_response_time', '?'):.3f}s")

            # Alert system for performance drops
            if metrics and metrics.get('failed_conversations', 0) > 0:
                gr.Markdown("⚠️ **Alert:** Some conversations failed! Check logs for details.")
            
            if metrics and metrics.get('average_response_time', 0) > 2.0:
                gr.Markdown("🐌 **Alert:** High response time detected! Average > 2 seconds.")
            
            conversation_list = gr.Dropdown(
                choices=conversation_ids,
                label="Select Conversation to View",
                value=conversation_ids[0] if conversation_ids else None
            )
            view_button = gr.Button("View Conversation", variant="primary")
            conversation_display = gr.Markdown("Select a conversation above to view details.")
            
            def view_conversation(selected_conv):
                if selected_conv:
                    conv_data = load_conversation(selected_conv)
                    return format_conversation(conv_data)
                return "No conversation selected."
            
            view_button.click(
                fn=view_conversation,
                inputs=[conversation_list],
                outputs=[conversation_display]
            )
        
        with gr.Tab("📁 Files"):
            gr.Markdown("### Generated Files")
            data_dir = Path("data/conversations")
            if data_dir.exists():
                files = list(data_dir.glob("*.json"))
                file_list = [f.name for f in files]
                gr.Markdown(f"**Generated {len(file_list)} conversation files:**")
                for file in file_list:
                    gr.Markdown(f"- {file}")
            else:
                gr.Markdown("No conversation files found.")
    
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        show_error=True,
        share=False,
        debug=True
    )
