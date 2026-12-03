import streamlit as st
from backend import admin_service as service
from backend.admin_ui import guard, perform

token = guard('Models', 'Control which architectures users can select.')
rows = service.models_overview(token)
st.dataframe(rows, hide_index=True, width='stretch', alt='Model availability and checkpoint file status')
st.caption('File presence does not confirm that a model fits in available RAM. Remote checkpoint loading is verified in Kaggle.')
selected = st.selectbox('Model', [r['Model'] for r in rows], key='admin_model')
if selected in {r['Model'] for r in rows}:
    current = next(r['Enabled'] for r in rows if r['Model'] == selected)
    with st.form('admin_model_form'):
        enabled = st.checkbox('Available in the user workspace', value=current, key='admin_enabled_' + selected)
        submitted = st.form_submit_button('Save model availability', type='primary')
    if submitted:
        perform(service.set_model_enabled, token, selected, enabled, message='Model availability updated.')
st.caption('Changes apply to new requests. An inference already in progress is allowed to finish.')
