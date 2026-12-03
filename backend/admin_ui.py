"""Shared, lightweight presentation helpers for administrator pages."""
from datetime import datetime, timezone, timedelta
import streamlit as st
from backend import admin_service as service


def guard(title, description):
    token = st.session_state.get('login_token')
    try:
        service.require_admin(token)
    except PermissionError:
        st.error('Administrator access is required. Sign in with an active admin account.')
        st.stop()
    st.title(title)
    st.caption(description)
    notice = st.session_state.pop('admin_notice', None)
    if notice:
        st.success(notice)
    return token


def perform(function, *args, message):
    try:
        function(*args)
    except (ValueError, PermissionError, RuntimeError) as exc:
        st.error(str(exc))
        return
    st.session_state['admin_notice'] = message
    st.rerun()


def timestamp(value):
    return datetime.fromtimestamp(value, timezone(timedelta(hours=6))).strftime('%d %b %Y, %I:%M:%S %p') if value else '—'


def display_log(rows, *, label):
    if not rows:
        st.info('No activity recorded yet.')
        return
    readable = [{('Time (Dhaka)' if k == 'at' else k.replace('_', ' ').title()):
                 (timestamp(v) if k == 'at' else round(v, 2) if k == 'duration' and v is not None else v)
                 for k, v in row.items()} for row in rows]
    st.dataframe(readable, hide_index=True, width='stretch', alt=label)
