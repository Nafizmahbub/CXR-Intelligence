import streamlit as st
from backend import accounts


def require_login():
    accounts.initialize()
    user = accounts.current_user(st.session_state.get('login_token'))
    if user:
        with st.container(horizontal=True, vertical_alignment='center'):
            st.caption(f"Signed in as {user['display_name']} ({user['username']}) · {user['role'].title()}")
            if st.button('Log out', key='logout'):
                accounts.logout(st.session_state.get('login_token'))
                st.session_state.clear()
                st.rerun()
        return user
    # Clear uploaded images, old reports and remote credentials when a session expires.
    for key in list(st.session_state):
        if key not in {'login_username', 'login_password', 'FormSubmitter:login_form-Sign in'}:
            del st.session_state[key]
    # Keep login styling scoped so the signed-in workspace stays full width.
    st.html("""
        <style>
        .st-key-login_shell { min-height: 65vh; }
        .st-key-login_card {
            background: var(--st-secondary-background-color, #FFFFFF);
            border: 1px solid rgba(128, 145, 170, 0.22);
            border-radius: 20px;
            padding: 32px;
            box-shadow: 0 12px 40px rgba(23, 43, 77, 0.08);
        }
        .st-key-login_card h1 { font-size: 2rem; letter-spacing: -0.04em; }
        @media (max-width: 600px) {
            .st-key-login_shell { min-height: 55vh; }
            .st-key-login_card { padding: 24px 20px; }
            .st-key-login_card h1 { font-size: 1.75rem; }
        }
        </style>
    """)
    with st.container(key='login_shell', horizontal=True,
                      horizontal_alignment='center', vertical_alignment='center'):
        with st.container(key='login_card', width=480, gap='medium'):
            st.title('CXR Intelligence', anchor=False, text_alignment='center')
            st.caption('Sign in to your research workspace', text_alignment='center')
            with st.form('login_form', clear_on_submit=True, border=False):
                username = st.text_input('Username', key='login_username', max_chars=64)
                password = st.text_input('Password', type='password', key='login_password', max_chars=1024)
                submitted = st.form_submit_button('Sign in', type='primary', width='stretch')
            if submitted:
                token = accounts.authenticate(username, password)
                if token:
                    st.session_state.clear()
                    st.session_state.login_token = token
                    st.rerun()
                st.error('Sign-in failed. Check your details, or wait 5 minutes after repeated failed attempts.')
    st.stop()
