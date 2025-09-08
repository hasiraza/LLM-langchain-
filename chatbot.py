from flask import Flask, render_template, request, jsonify, session
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
import json
import os
from datetime import datetime
from typing import List, Dict
import uuid

load_dotenv()

class ConversationStorage:
    """Handles permanent storage of conversation history"""
    
    def __init__(self, filename="conversation_history.json"):
        self.filename = filename
        self.data = self.load_data()
    
    def load_data(self):
        """Load existing conversation history"""
        if os.path.exists(self.filename):
            try:
                with open(self.filename, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except (json.JSONDecodeError, FileNotFoundError):
                return self._get_default_structure()
        return self._get_default_structure()
    
    def _get_default_structure(self):
        """Default data structure"""
        return {
            "sessions": [],
            "current_session": {
                "id": 1,
                "start_time": datetime.now().isoformat(),
                "messages": [],
                "title": "New Chat"
            },
            "statistics": {
                "total_sessions": 0,
                "total_messages": 0
            }
        }
    
    def save_data(self):
        """Save conversation data to file"""
        try:
            with open(self.filename, 'w', encoding='utf-8') as f:
                json.dump(self.data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"Error saving conversation: {e}")
    
    def generate_session_title(self, first_message: str) -> str:
        """Generate a title for the session based on first message"""
        if len(first_message) <= 50:
            return first_message
        return first_message[:47] + "..."
    
    def add_message(self, role: str, content: str):
        """Add a message to current session"""
        message = {
            "role": role,  # "human" or "ai"
            "content": content,
            "timestamp": datetime.now().isoformat()
        }
        
        self.data["current_session"]["messages"].append(message)
        self.data["statistics"]["total_messages"] += 1
        
        # Update session title if this is the first human message
        if role == "human" and len(self.data["current_session"]["messages"]) == 1:
            self.data["current_session"]["title"] = self.generate_session_title(content)
        
        self.save_data()
    
    def start_new_session(self):
        """Start a new conversation session"""
        # Save current session if it has messages
        if self.data["current_session"]["messages"]:
            self.data["current_session"]["end_time"] = datetime.now().isoformat()
            self.data["sessions"].append(self.data["current_session"].copy())
            self.data["statistics"]["total_sessions"] += 1
        
        # Create new session
        session_id = len(self.data["sessions"]) + 1
        self.data["current_session"] = {
            "id": session_id,
            "start_time": datetime.now().isoformat(),
            "messages": [],
            "title": "New Chat"
        }
        self.save_data()
    
    def load_session(self, session_id: int):
        """Load a specific session as current session"""
        # Save current session if it has messages
        if self.data["current_session"]["messages"]:
            self.data["current_session"]["end_time"] = datetime.now().isoformat()
            # Update existing session or add as new
            session_exists = False
            for i, session in enumerate(self.data["sessions"]):
                if session["id"] == self.data["current_session"]["id"]:
                    self.data["sessions"][i] = self.data["current_session"].copy()
                    session_exists = True
                    break
            
            if not session_exists:
                self.data["sessions"].append(self.data["current_session"].copy())
                self.data["statistics"]["total_sessions"] += 1
        
        # Find and load the requested session
        for session in self.data["sessions"]:
            if session["id"] == session_id:
                self.data["current_session"] = session.copy()
                # Remove end_time as it's now current
                if "end_time" in self.data["current_session"]:
                    del self.data["current_session"]["end_time"]
                self.save_data()
                return True
        return False
    
    def get_recent_messages(self, count: int = 10) -> List[Dict]:
        """Get recent messages for context"""
        return self.data["current_session"]["messages"][-count:]
    
    def get_session_list(self) -> List[Dict]:
        """Get list of all sessions for sidebar"""
        sessions = []
        
        # Add current session if it has messages
        if self.data["current_session"]["messages"]:
            current = self.data["current_session"].copy()
            current["is_current"] = True
            sessions.append(current)
        
        # Add completed sessions (most recent first)
        completed_sessions = sorted(
            self.data["sessions"], 
            key=lambda x: x.get("start_time", ""), 
            reverse=True
        )
        
        for session in completed_sessions:
            session_copy = session.copy()
            session_copy["is_current"] = False
            sessions.append(session_copy)
        
        return sessions
    
    def get_statistics(self) -> Dict:
        """Get conversation statistics"""
        current_messages = len(self.data["current_session"]["messages"])
        return {
            "total_sessions": self.data["statistics"]["total_sessions"],
            "total_messages": self.data["statistics"]["total_messages"],
            "current_session_messages": current_messages,
            "sessions_count": len(self.data["sessions"])
        }

class PersistentChatbot:
    """Enhanced chatbot with permanent conversation storage"""
    
    def __init__(self):
        self.model = init_chat_model("gemini-2.0-flash-exp", model_provider="google_genai")
        self.storage = ConversationStorage("ethicallogix_conversations.json")
        
        # Load conversation history for context (last 10 messages)
        self.conversation_context = self.storage.get_recent_messages(10)
    
    def get_context_messages(self) -> str:
        """Format recent conversation history for model context"""
        if not self.conversation_context:
            return ""
        
        context_text = "\nRecent conversation context:\n"
        for msg in self.conversation_context[-5:]:  # Last 5 messages
            role = "You" if msg["role"] == "human" else "Ethicallogix"
            context_text += f"{role}: {msg['content']}\n"
        
        return context_text + "\nCurrent conversation:\n"
    
    def clean_response_text(self, text: str) -> str:
        """Clean AI response text from unwanted formatting"""
        if not text:
            return text
            
        # Remove markdown strikethrough (~~text~~)
        import re
        text = re.sub(r'~~(.+?)~~', r'\1', text)
        
        # Remove asterisk-based formatting
        # Remove bold/italic (**text** or ***text***)
        text = re.sub(r'\*{1,3}([^*]+?)\*{1,3}', r'\1', text)
        
        # Remove standalone asterisks patterns
        text = re.sub(r'\*{2,}', '', text)
        
        # Remove other common markdown elements if needed
        text = re.sub(r'`([^`]+?)`', r'\1', text)  # Remove backticks
        
        # Clean up extra whitespace
        text = re.sub(r'\n\s*\n', '\n\n', text)  # Clean multiple newlines
        text = text.strip()
        
        return text
    
    def chat(self, user_text: str) -> str:
        """Process user input and generate response with context"""
        try:
            # Add context from conversation history
            context = self.get_context_messages()
            prompt_with_context = context + f"Human: {user_text}\n\nEthicallogix:"
            
            # Get AI response
            response = self.model.invoke(f'you are a ethicallofix Ai assitant names as hasi made by Ethicallogix{prompt_with_context}')
            ai_response = response.content
            
            # Clean the response text
            ai_response = self.clean_response_text(ai_response)
            
            # Save both messages to permanent storage
            self.storage.add_message("human", user_text)
            self.storage.add_message("ai", ai_response)
            
            # Update context
            self.conversation_context = self.storage.get_recent_messages(10)
            
            return ai_response
            
        except Exception as e:
            error_msg = f"Sorry, I encountered an error: {e}"
            self.storage.add_message("human", user_text)
            self.storage.add_message("ai", error_msg)
            return error_msg
    
    def get_chat_history(self):
        """Get current session messages"""
        return self.storage.data["current_session"]["messages"]
    
    def get_session_list(self):
        """Get list of all sessions for sidebar"""
        return self.storage.get_session_list()
    
    def load_session(self, session_id: int):
        """Load a specific session"""
        success = self.storage.load_session(session_id)
        if success:
            self.conversation_context = self.storage.get_recent_messages(10)
        return success
    
    def new_session(self):
        """Start a new conversation session"""
        self.storage.start_new_session()
        self.conversation_context = []
        return True
    
    def get_statistics(self):
        """Get conversation statistics"""
        return self.storage.get_statistics()

# Initialize Flask app
app = Flask(__name__)
app.secret_key = os.urandom(24)

# Initialize chatbot
chatbot = PersistentChatbot()

@app.route('/')
def index():
    """Main chat interface"""
    # Initialize session ID if not exists
    if 'session_id' not in session:
        session['session_id'] = str(uuid.uuid4())
    
    return render_template('index.html')

@app.route('/api/chat', methods=['POST'])
def api_chat():
    """API endpoint for chat messages"""
    try:
        data = request.get_json()
        user_message = data.get('message', '').strip()
        
        if not user_message:
            return jsonify({'error': 'Empty message'}), 400
        
        # Get AI response
        ai_response = chatbot.chat(user_message)
        
        return jsonify({
            'response': ai_response,
            'timestamp': datetime.now().strftime('%H:%M')
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/history')
def api_history():
    """Get chat history"""
    try:
        history = chatbot.get_chat_history()
        return jsonify({'history': history})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/sessions')
def api_sessions():
    """Get all sessions for sidebar"""
    try:
        sessions = chatbot.get_session_list()
        return jsonify({'sessions': sessions})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/load-session', methods=['POST'])
def api_load_session():
    """Load a specific session"""
    try:
        data = request.get_json()
        session_id = data.get('session_id')
        
        if not session_id:
            return jsonify({'error': 'Session ID required'}), 400
        
        success = chatbot.load_session(int(session_id))
        if success:
            history = chatbot.get_chat_history()
            return jsonify({
                'success': True, 
                'history': history,
                'message': f'Loaded session {session_id}'
            })
        else:
            return jsonify({'error': 'Session not found'}), 404
            
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/new-session', methods=['POST'])
def api_new_session():
    """Start new chat session"""
    try:
        chatbot.new_session()
        return jsonify({'success': True, 'message': 'New session started'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/all-conversations')
def api_all_conversations():
    """Get all conversation history"""
    try:
        return jsonify(chatbot.storage.data)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)