import streamlit as st

from langraph_backend_database import (
    chat_stream,
    chatbot,
    generate_title,
    load_thread_titles,
    retrieve_all_thread,
    save_thread_title,
)

from langchain_core.messages import HumanMessage
import uuid

# generation of thread id
# kyonki hr chat ke pass unique thread id honi chahiye!!!, yep that is it
def generate_thread_id():
    thread_id = uuid.uuid4()
    return thread_id



def reset_chat():
    thread_id = generate_thread_id()
    st.session_state['thread_id'] = thread_id
    add_thread(st.session_state['thread_id'])
    st.session_state['message_history'] = [] # reseting the message history

#### session setup st.session_state -> dict -> 

def add_thread(thread_id):
    if thread_id not in st.session_state['chat_threads']:
        st.session_state['chat_threads'].append(thread_id)


def load_conversation(thread_id):
    state = chatbot.get_state(config = {'configurable': {'thread_id': thread_id}})
    return state.values.get('messages', [])

if 'message_history' not in st.session_state:
    st.session_state['message_history'] = []

if 'thread_id' not in st.session_state:
    st.session_state['thread_id'] = generate_thread_id()
    
if 'chat_threads' not in st.session_state:
    st.session_state['chat_threads'] = list(retrieve_all_thread())
    
if 'thread_titles' not in st.session_state:
    st.session_state['thread_titles'] = load_thread_titles()

add_thread(st.session_state['thread_id'])

# configuration

CONFIG = {
    "configurable": {
        "thread_id": st.session_state['thread_id']
    },
    "metadata": {
        "thread_id": str(st.session_state['thread_id'])
    },
    "run_name": "chat_turn",
}

## Side bar ui
st.sidebar.title('Chat History')

if st.sidebar.button('New Chat'):
    reset_chat()

st.sidebar.header('Recent Chats')

for thread_id in st.session_state['chat_threads'][::-1]:
    title = st.session_state['thread_titles'].get(str(thread_id), 'NewChat')
    if st.sidebar.button(title, key=str(thread_id)):
        st.session_state['thread_id'] = thread_id
        messages = load_conversation(thread_id)
        
        temp_messages = []
        for messages in messages:
            if isinstance(messages, HumanMessage):
                temp_messages.append({'role': 'user', 'content': messages.content})
            else:
                temp_messages.append({'role': 'assistant', 'content': messages.content})
        st.session_state['message_history'] = temp_messages



# loading the conversation history
for message in st.session_state['message_history']:
    with st.chat_message(message['role']):
        st.text(message['content'])

#{'role': 'user', 'content': 'Hi'}
#{'role': 'assistant', 'content': 'Hi=ello'}

user_input = st.chat_input('Type here')

if user_input:
    current_thread = str(st.session_state['thread_id'])
    if current_thread not in st.session_state['thread_titles']:
        title = generate_title(user_input, thread_id=current_thread)
        st.session_state['thread_titles'][current_thread] = title
        save_thread_title(current_thread, title)

    # first add the message to message_history
    st.session_state['message_history'].append({'role': 'user', 'content': user_input})
    with st.chat_message('user'):
        st.text(user_input)

    with st.chat_message('assistant'):
        ai_message = st.write_stream(
            chat_stream(user_input, CONFIG['configurable']['thread_id'], config=CONFIG)
        )
    # first add the message to message_history
    st.session_state['message_history'].append({'role': 'assistant', 'content': ai_message})
