import streamlit as st
import psutil
from backend import admin_service as service
from backend.admin_ui import guard, display_log
from backend.model_memory import runtime_status

token = guard('Admin overview', 'Manage access and monitor CXR Intelligence from one place.')
st.button('Refresh overview', icon=':material/refresh:', key='admin_refresh')
counts = service.overview(token)
with st.container(horizontal=True):
    st.metric('User accounts', counts['users'], border=True)
    st.metric('Active accounts', counts['active_users'], border=True)
    st.metric('Active sessions', counts['sessions'], border=True)
with st.container(horizontal=True):
    st.metric('Inference requests', counts['requests'], border=True)
    st.metric('Successful', counts['success'], border=True)
    st.metric('Failed', counts['failed'], border=True)
st.caption('Request counts begin when activity logging was enabled.')
left, right = st.columns(2)
with left, st.container(border=True):
    st.subheader('Local computer', anchor=False)
    memory = psutil.virtual_memory()
    st.metric('Available RAM', f'{memory.available / 1024**3:.1f} GB')
    state = runtime_status()
    st.write('Inference: ' + ('Busy' if state['busy'] else 'Ready'))
    st.caption('Current model: ' + (state['model'] or 'None'))
    st.caption('Status applies to this running application process.')
with right, st.container(border=True):
    st.subheader('Kaggle GPU', anchor=False)
    status = service.gpu_status(token)
    st.write('Connection configured' if status['configured'] else 'Connection not configured')
    st.caption(status['last_test'])
    st.page_link('app_pages/gpu.py', label='Manage GPU connection', icon=':material/cloud:')
st.subheader('Recent inference activity', anchor=False)
display_log(service.activity(token)[:10], label='Ten most recent inference requests')
