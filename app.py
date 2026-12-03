import streamlit as st
from backend.login_ui import require_login

st.set_page_config(page_title='CXR Intelligence', page_icon='🩻', layout='wide')
user = require_login()
workspace = st.Page('app_pages/workspace.py', title='Research workspace', icon=':material/radiology:',
                    default=user['role'] != 'admin', url_path='workspace',
                    help='Upload an X-ray, select a model and generate a report.')
if user['role'] == 'admin':
    pages = [
        st.Page('app_pages/overview.py', title='Overview', icon=':material/dashboard:', default=True,
                help='Account counts, inference activity and system status.'),
        st.Page('app_pages/users.py', title='Users & sessions', icon=':material/group:',
                help='Create users, manage access, reset passwords and revoke sessions.'),
        st.Page('app_pages/models.py', title='Models', icon=':material/memory:',
                help='Check saved files and enable or disable model choices.'),
        st.Page('app_pages/gpu.py', title='GPU connection', icon=':material/cloud:',
                help='Configure and test the shared Kaggle inference connection.'),
        st.Page('app_pages/activity.py', title='Activity logs', icon=':material/history:',
                help='Review request outcomes and administrative changes.'),
        workspace,
    ]
else:
    pages = [workspace]
st.navigation(pages, position='top' if user['role'] == 'admin' else 'hidden').run()
