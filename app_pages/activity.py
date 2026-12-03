import streamlit as st
from backend import admin_service as service
from backend.admin_ui import guard, display_log

token = guard('Activity logs', 'Review inference outcomes and administrative changes.')
kind = st.segmented_control('Log type', ['Inference', 'Administration'], default='Inference', key='admin_log_type')
st.button('Refresh logs', icon=':material/refresh:', key='admin_logs_refresh')
rows = service.activity(token, 'admin' if kind == 'Administration' else 'inference')
if kind != 'Administration':
    status = st.selectbox('Outcome', ['All', 'success', 'failed', 'running'], key='admin_log_status')
    if status != 'All':
        rows = [r for r in rows if r['status'] == status]
search = st.text_input('Search activity', key='admin_log_search', placeholder='User, model or action')
if search:
    rows = [r for r in rows if search.lower() in ' '.join(str(v) for v in r.values()).lower()]
display_log(rows, label='Administrative activity' if kind == 'Administration' else 'Inference activity')
st.caption('Shows up to 500 recent records. Images, report text, passwords and session tokens are not stored in these logs.')
if kind != 'Administration':
    st.caption('A request marked running may have been interrupted by a server restart; check Overview for current activity.')
