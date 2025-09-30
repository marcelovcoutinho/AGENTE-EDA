"""
Interface Streamlit para o Agente de Análise Exploratória de Dados
"""

import streamlit as st
import pandas as pd
import os
import json
from typing import Dict, List
import plotly.graph_objects as go
import plotly.express as px
from data_analysis_agent import create_agent
import tempfile
import shutil

# Configuração da página
st.set_page_config(
    page_title="Agente EDA - Análise Exploratória de Dados",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS customizado
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
        border-left: 4px solid #1f77b4;
        background-color: #f8f9fa;
    }
    .user-message {
        background-color: #e3f2fd;
        border-left-color: #2196f3;
    }
    .agent-message {
        background-color: #512257;
        border-left-color: #9c27b0;
    }
    .code-block {
        background-color: #f5f5f5;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #ddd;
        font-family: 'Courier New', monospace;
        font-size: 0.9rem;
    }
    .metric-card {
        background-color: white;
        padding: 1rem;
        border-radius: 0.5rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

def initialize_session_state():
    """Inicializa o estado da sessão"""
    if 'agent' not in st.session_state:
        st.session_state.agent = None
    if 'dataframe' not in st.session_state:
        st.session_state.dataframe = None
    if 'dataframe_info' not in st.session_state:
        st.session_state.dataframe_info = None
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    if 'analysis_history' not in st.session_state:
        st.session_state.analysis_history = []
    if 'openai_api_key' not in st.session_state:
        st.session_state.openai_api_key = ""

def load_sample_data():
    """Carrega dados de exemplo"""
    sample_path = "/home/ubuntu/data/creditcard.csv"
    if os.path.exists(sample_path):
        return sample_path
    return None

def display_dataframe_info(df: pd.DataFrame, df_info: Dict):
    """Exibe informações sobre o dataframe"""
    st.subheader("📋 Informações do Dataset")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Linhas", f"{df_info['shape'][0]:,}")
    with col2:
        st.metric("Colunas", df_info['shape'][1])
    with col3:
        st.metric("Memória", f"{df_info['memory_usage'] / 1024 / 1024:.1f} MB")
    with col4:
        null_count = sum(df_info['null_counts'].values())
        st.metric("Valores Nulos", f"{null_count:,}")
    
    # Mostrar tipos de dados
    with st.expander("🔍 Detalhes das Colunas"):
        col_info = pd.DataFrame({
            'Coluna': df_info['columns'],
            'Tipo': [str(df_info['dtypes'][col]) for col in df_info['columns']],
            'Valores Nulos': [df_info['null_counts'][col] for col in df_info['columns']]
        })
        st.dataframe(col_info, use_container_width=True)
    
    # Mostrar amostra dos dados
    with st.expander("👀 Amostra dos Dados"):
        st.dataframe(df.head(10), use_container_width=True)

def display_chat_message(message: Dict, is_user: bool = True):
    """Exibe uma mensagem do chat"""
    css_class = "user-message" if is_user else "agent-message"
    icon = "🧑‍💻" if is_user else "🤖"
    
    st.markdown(f"""
    <div class="chat-message {css_class}">
        <strong>{icon} {'Você' if is_user else 'Agente EDA'}:</strong><br>
        {message['content']}
    </div>
    """, unsafe_allow_html=True)
    
    # Mostrar código se disponível
    if not is_user and 'code' in message and message['code']:
        with st.expander("📝 Código Gerado"):
            st.code(message['code'], language='python')
    
    # Mostrar gráficos se disponíveis
    if not is_user and 'charts' in message:
        for chart_path in message['charts']:
            if os.path.exists(chart_path):
                if chart_path.endswith('.html'):
                    with open(chart_path, 'r') as f:
                        st.components.v1.html(f.read(), height=500)
                elif chart_path.endswith('.png'):
                    st.image(chart_path)

def get_suggested_questions(df_info: Dict) -> List[str]:
    """Gera perguntas sugeridas baseadas no dataset"""
    questions = [
        "Quais são as estatísticas descritivas básicas do dataset?",
        "Qual a distribuição das variáveis numéricas?",
        "Existem valores atípicos (outliers) nos dados?",
        "Como as variáveis estão correlacionadas entre si?",
    ]
    
    # Adicionar perguntas específicas baseadas nas colunas
    columns = df_info.get('columns', [])
    
    if 'Class' in columns:
        questions.extend([
            "Qual a distribuição da variável Class?",
            "Como as outras variáveis se relacionam com Class?"
        ])
    
    if 'Amount' in columns:
        questions.extend([
            "Qual a distribuição dos valores de Amount?",
            "Existem padrões nos valores de Amount?"
        ])
    
    if 'Time' in columns:
        questions.extend([
            "Existem padrões temporais nos dados?",
            "Como a atividade varia ao longo do tempo?"
        ])
    
    return questions

def main():
    """Função principal da aplicação"""
    initialize_session_state()
    
    # Cabeçalho
    st.markdown('<h1 class="main-header">🤖 Agente EDA - Análise Exploratória de Dados</h1>', 
                unsafe_allow_html=True)
    
    st.markdown("""
    Este agente utiliza **LangChain** e **LangGraph** para realizar análises exploratórias 
    automatizadas em qualquer arquivo CSV. Faça perguntas em linguagem natural e receba 
    análises detalhadas com gráficos e insights.
    """)
    
    # Sidebar para configuração
    with st.sidebar:
        st.header("⚙️ Configuração")
        
        # Configuração da API Key
        api_key = st.text_input(
            "OpenAI API Key",
            type="password",
            value=st.session_state.openai_api_key,
            help="Insira sua chave da API OpenAI"
        )
        
        if api_key:
            st.session_state.openai_api_key = api_key
            if st.session_state.agent is None:
                try:
                    st.session_state.agent = create_agent(api_key)
                    st.success("✅ Agente inicializado!")
                except Exception as e:
                    st.error(f"❌ Erro ao inicializar agente: {str(e)}")
        
        st.divider()
        
        # Upload de arquivo
        st.header("📁 Carregar Dataset")
        
        uploaded_file = st.file_uploader(
            "Escolha um arquivo CSV",
            type=['csv'],
            help="Faça upload de qualquer arquivo CSV para análise"
        )
        
        # Opção de usar dados de exemplo
        if st.button("📊 Usar Dataset de Exemplo"):
            sample_path = load_sample_data()
            if sample_path:
                try:
                    if st.session_state.agent:
                        df, df_info = st.session_state.agent.load_csv(sample_path)
                        st.session_state.dataframe = df
                        st.session_state.dataframe_info = df_info
                        st.session_state.chat_history = []
                        st.session_state.analysis_history = []
                        st.success("✅ Dataset de exemplo carregado!")
                        st.rerun()
                    else:
                        st.error("❌ Configure a API Key primeiro!")
                except Exception as e:
                    st.error(f"❌ Erro ao carregar dataset: {str(e)}")
        
        # Processar upload
        if uploaded_file is not None:
            try:
                if st.session_state.agent:
                    # Salvar arquivo temporariamente
                    with tempfile.NamedTemporaryFile(delete=False, suffix='.csv') as tmp_file:
                        tmp_file.write(uploaded_file.getvalue())
                        tmp_path = tmp_file.name
                    
                    # Carregar dados
                    df, df_info = st.session_state.agent.load_csv(tmp_path)
                    st.session_state.dataframe = df
                    st.session_state.dataframe_info = df_info
                    st.session_state.chat_history = []
                    st.session_state.analysis_history = []
                    
                    # Limpar arquivo temporário
                    os.unlink(tmp_path)
                    
                    st.success("✅ Arquivo carregado com sucesso!")
                    st.rerun()
                else:
                    st.error("❌ Configure a API Key primeiro!")
            except Exception as e:
                st.error(f"❌ Erro ao processar arquivo: {str(e)}")
        
        # Estatísticas da sessão
        if st.session_state.analysis_history:
            st.divider()
            st.header("📈 Estatísticas da Sessão")
            st.metric("Análises Realizadas", len(st.session_state.analysis_history))
    
    # Área principal
    if st.session_state.dataframe is not None and st.session_state.dataframe_info is not None:
        # Mostrar informações do dataset
        display_dataframe_info(st.session_state.dataframe, st.session_state.dataframe_info)
        
        st.divider()
        
        # Interface de chat
        st.subheader("💬 Chat com o Agente")
        
        # Perguntas sugeridas
        suggested_questions = get_suggested_questions(st.session_state.dataframe_info)
        
        with st.expander("💡 Perguntas Sugeridas"):
            cols = st.columns(2)
            for i, question in enumerate(suggested_questions):
                col = cols[i % 2]
                if col.button(question, key=f"suggested_{i}"):
                    st.session_state.user_input = question
        
        # Histórico do chat
        chat_container = st.container()
        
        with chat_container:
            for message in st.session_state.chat_history:
                display_chat_message(message, message['is_user'])
        
        # Input do usuário
        user_input = st.text_input(
            "Faça sua pergunta sobre os dados:",
            key="user_input",
            placeholder="Ex: Qual a distribuição da variável Class?"
        )
        
        col1, col2, col3 = st.columns([1, 1, 2])
        
        with col1:
            if st.button("🚀 Analisar", type="primary"):
                if user_input and st.session_state.agent:
                    # Adicionar pergunta do usuário ao histórico
                    st.session_state.chat_history.append({
                        'content': user_input,
                        'is_user': True
                    })
                    
                    # Mostrar indicador de processamento
                    with st.spinner("🤖 Analisando dados..."):
                        try:
                            # Executar análise
                            result = st.session_state.agent.analyze_question(
                                user_input,
                                st.session_state.dataframe,
                                st.session_state.dataframe_info,
                                st.session_state.analysis_history
                            )
                            
                            # Atualizar histórico
                            st.session_state.analysis_history = result['analysis_history']
                            
                            # Adicionar resposta ao chat
                            agent_message = {
                                'content': result['response'],
                                'is_user': False,
                                'code': result.get('code', ''),
                                'charts': []
                            }
                            
                            # Verificar se há gráficos gerados
                            chart_dir = "/tmp/charts"
                            if os.path.exists(chart_dir):
                                for file in os.listdir(chart_dir):
                                    if file.endswith(('.png', '.html')):
                                        agent_message['charts'].append(os.path.join(chart_dir, file))
                            
                            st.session_state.chat_history.append(agent_message)
                            
                            st.rerun()
                            
                        except Exception as e:
                            st.error(f"❌ Erro na análise: {str(e)}")
                elif not user_input:
                    st.warning("⚠️ Digite uma pergunta primeiro!")
                else:
                    st.error("❌ Configure a API Key primeiro!")
        
        with col2:
            if st.button("🧠 Gerar Conclusões"):
                if st.session_state.analysis_history and st.session_state.agent:
                    with st.spinner("🤖 Gerando conclusões..."):
                        try:
                            conclusions = st.session_state.agent.generate_conclusions(
                                st.session_state.analysis_history
                            )
                            
                            # Adicionar conclusões ao chat
                            st.session_state.chat_history.append({
                                'content': f"**📋 Conclusões da Análise:**\n\n{conclusions}",
                                'is_user': False
                            })
                            
                            st.rerun()
                            
                        except Exception as e:
                            st.error(f"❌ Erro ao gerar conclusões: {str(e)}")
                else:
                    st.warning("⚠️ Realize algumas análises primeiro!")
        
        with col3:
            if st.button("🗑️ Limpar Histórico"):
                st.session_state.chat_history = []
                st.session_state.analysis_history = []
                # Limpar gráficos
                chart_dir = "/tmp/charts"
                if os.path.exists(chart_dir):
                    shutil.rmtree(chart_dir)
                    os.makedirs(chart_dir, exist_ok=True)
                st.rerun()
    
    else:
        # Tela inicial
        st.info("👆 Configure sua API Key e carregue um arquivo CSV para começar a análise!")
        
        # Informações sobre o agente
        st.subheader("🎯 Funcionalidades do Agente")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            **📊 Análises Disponíveis:**
            - Estatísticas descritivas
            - Distribuições de variáveis
            - Detecção de outliers
            - Análise de correlações
            - Padrões temporais
            - Agrupamentos (clusters)
            """)
        
        with col2:
            st.markdown("""
            **🎨 Visualizações:**
            - Histogramas e distribuições
            - Gráficos de dispersão
            - Mapas de calor (heatmaps)
            - Box plots
            - Séries temporais
            - Gráficos interativos
            """)
        
        st.subheader("🚀 Como Usar")
        st.markdown("""
        1. **Configure** sua OpenAI API Key na barra lateral
        2. **Carregue** um arquivo CSV ou use o dataset de exemplo
        3. **Faça perguntas** em linguagem natural sobre os dados
        4. **Receba** análises detalhadas com gráficos e insights
        5. **Gere conclusões** baseadas nas análises realizadas
        """)

if __name__ == "__main__":
    main()
