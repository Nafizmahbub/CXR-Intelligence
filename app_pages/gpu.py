import streamlit as st
from backend import admin_service as service
from backend.admin_ui import guard, perform

token = guard('GPU connection', 'Connect the hybrid model once so users can generate reports without entering connection details.')
status = service.gpu_status(token)
with st.container(border=True):
    st.subheader('Kaggle inference session', anchor=False)
    st.write('Configured' if status['configured'] else 'Not configured')
    st.caption(status['last_test'])
    with st.form('admin_gpu_form', clear_on_submit=True):
        url = st.text_input('Session URL', value=status['url'], placeholder='https://your-session.gradio.live',
                            key='admin_gpu_url', max_chars=256)
        password = st.text_input('Session password', type='password', key='admin_gpu_password', max_chars=1024,
                                 help='Leave blank to keep the saved password for the same URL.')
        save = st.form_submit_button('Save connection', type='primary')
    if save:
        perform(service.save_gpu, token, url, password, message='GPU connection saved. Test it before the demonstration.')
    st.caption('The saved password is encrypted for this Windows account and is never displayed to users.')
    if st.button('Test saved connection', key='admin_gpu_test', icon=':material/wifi:', disabled=not status['configured']):
        try:
            with st.spinner('Checking authentication and prediction endpoint…'):
                ok, message = service.test_gpu(token)
            if ok:
                st.success(message)
            else:
                st.error(message)
        except (ValueError, RuntimeError, PermissionError) as exc:
            st.error(str(exc))
    st.caption('The connection test does not upload an image or run the model.')
with st.expander('Disconnect the service'):
    confirmed = st.checkbox('Remove the saved connection details', key='admin_gpu_disconnect_confirm')
    if st.button('Disconnect GPU', key='admin_gpu_clear', disabled=not confirmed):
        if confirmed:
            perform(service.clear_gpu, token, message='Saved GPU connection removed.')
