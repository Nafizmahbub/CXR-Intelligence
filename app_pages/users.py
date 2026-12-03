import time
import streamlit as st
from backend import admin_service as service
from backend.admin_ui import guard, perform, timestamp

token = guard('Users & sessions', 'Create accounts, manage access and end active sessions.')
users = service.list_users(token)
search = st.text_input('Search users', key='admin_user_search', placeholder='Username or display name')
filtered = [u for u in users if search.lower() in (u['username'] + ' ' + u['display_name']).lower()]
st.dataframe([{'Username': u['username'], 'Display name': u['display_name'], 'Role': u['role'].title(),
               'Access': 'Active' if u['is_active'] else 'Deactivated',
               'Login': 'Locked until ' + timestamp(u['locked_until']) if u['locked_until'] > time.time() else 'Available'}
              for u in filtered], hide_index=True, width='stretch', alt='User accounts and access status')

with st.expander('Create a user', icon=':material/person_add:'):
    with st.form('admin_create_user', clear_on_submit=True):
        username = st.text_input('Username', key='admin_new_username', max_chars=64)
        display_name = st.text_input('Display name', key='admin_new_display', max_chars=100)
        role = st.selectbox('Role', ['user', 'admin'], format_func=str.title, key='admin_new_role')
        password = st.text_input('Password', type='password', key='admin_new_password', max_chars=1024)
        confirmation = st.text_input('Confirm password', type='password', key='admin_new_confirm', max_chars=1024)
        submitted = st.form_submit_button('Create account', type='primary')
    if submitted:
        if password != confirmation:
            st.error('The passwords do not match.')
        else:
            perform(service.create_user, token, username, display_name, password, role,
                    message='Account created. Share the login details with the user privately.')

st.subheader('Manage an account', anchor=False)
lookup = {u['id']: u for u in users}
uid = st.selectbox('Choose a user', list(lookup), format_func=lambda key: lookup[key]['username'],
                   index=None, placeholder='Select an account', key='admin_target_user')
if uid is not None and uid in lookup:
    chosen = lookup[uid]
    with st.form(f'admin_edit_{uid}'):
        display = st.text_input('Display name', value=chosen['display_name'], key=f'admin_display_{uid}', max_chars=100)
        role = st.selectbox('Role', ['user', 'admin'], index=['user', 'admin'].index(chosen['role']),
                            format_func=str.title, key=f'admin_role_{uid}')
        active = st.checkbox('Account is active', value=bool(chosen['is_active']), key=f'admin_active_{uid}')
        st.caption('Deactivation blocks sign-in. Access changes also revoke existing sessions.')
        confirmed = st.checkbox('Confirm role or account-access changes', key=f'admin_confirm_access_{uid}')
        save = st.form_submit_button('Save account', type='primary')
    if save:
        if (role != chosen['role'] or active != bool(chosen['is_active'])) and not confirmed:
            st.error('Confirm the access change before saving.')
        else:
            perform(service.update_user, token, uid, display, role, active, message='Account updated.')
    with st.expander('Reset password'):
        with st.form(f'admin_reset_{uid}', clear_on_submit=True):
            new_password = st.text_input('New password', type='password', key=f'admin_reset_password_{uid}', max_chars=1024)
            confirm_password = st.text_input('Confirm new password', type='password', key=f'admin_reset_confirm_{uid}', max_chars=1024)
            reset = st.form_submit_button('Reset password and end sessions')
        if reset:
            if new_password != confirm_password:
                st.error('The passwords do not match.')
            else:
                perform(service.reset_password, token, uid, new_password,
                        message='Password reset. The user must sign in again.')
    with st.container(horizontal=True):
        if st.button('Unlock account', key=f'admin_unlock_{uid}', icon=':material/lock_open:'):
            perform(service.unlock_user, token, uid, message='Login lockout cleared.')
        if st.button('End all sessions for this user', key=f'admin_revoke_{uid}', icon=':material/logout:'):
            perform(service.revoke_sessions, token, uid, message='Active sessions ended.')

st.subheader('Active sessions', anchor=False)
st.caption('Times are shown in Asia/Dhaka. Revoked sessions lose access on their next interaction or session check.')
sessions = service.list_sessions(token)
if sessions:
    st.dataframe([{'Username': s['username'], 'Role': s['role'].title(), 'Expires (Dhaka)': timestamp(s['expires_at'])}
                  for s in sessions], hide_index=True, width='stretch', alt='Active sign-in sessions')
else:
    st.info('There are no active sessions.')
