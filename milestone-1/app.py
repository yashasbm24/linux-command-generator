import streamlit as st
from dotenv import load_dotenv
from copilot import DEMOS, configured, generate, risk_warnings

load_dotenv()
st.set_page_config(page_title='Linux Command Copilot', page_icon='🐧')
st.title('Linux Command Copilot')
st.write('Describe a Linux task. Review a command, its explanation, and potential risks.')
st.caption('Ubuntu / Bash • Suggestions only • Commands are never executed by this app')
mode = st.sidebar.radio('Mode', ['Demo examples', 'Azure OpenAI'])
st.sidebar.caption('Demo examples are fixed responses, not AI-generated results.')
read_only = st.sidebar.checkbox('Request read-only commands', value=True)
st.sidebar.caption('This is a generation constraint, not a security guarantee.')
if mode == 'Demo examples':
    task = st.selectbox('Choose an example', list(DEMOS))
else:
    task = st.text_area('What would you like to do?', max_chars=3000,
                        placeholder='Which process is listening on TCP port 8080?')
    if not configured():
        st.info('Add your Azure settings to .env, then restart the app. See README.md.')

if st.button('Suggest command', type='primary', disabled=not task.strip()):
    try:
        with st.spinner('Preparing suggestion...'):
            result = DEMOS[task] if mode == 'Demo examples' else generate(task, read_only)
        if mode == 'Demo examples':
            st.info('Fixed demo response. No API request was made.')
        warnings = risk_warnings(result.command)
        st.code(result.command, language='bash')
        st.write(result.explanation)
        st.write('**Reported risk:** ' + result.risk_level)
        st.write('**Privileges:** ' + result.privileges)
        for warning in warnings:
            st.warning(warning)
        if not warnings:
            st.caption('No configured risk pattern matched. This does not establish safety or correctness.')
        st.write('**Assumptions:**')
        for assumption in result.assumptions:
            st.write('- ' + assumption)
        st.write('**Safer alternative:** ' + result.safer_alternative)
        st.caption('Bash syntax validation is not implemented in this first version.')
    except Exception:
        st.error('Unable to generate a suggestion. Check Azure credentials, deployment support for Responses and structured outputs, and network access. No command was executed.')
