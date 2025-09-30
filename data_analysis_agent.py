"""
Agente de Análise Exploratória de Dados (EDA)
Desenvolvido com LangChain e LangGraph para análise genérica de arquivos CSV
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import io
import base64
import os
import warnings
from typing import Dict, List, Any, Optional, Tuple
import json

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

warnings.filterwarnings('ignore')

class DataAnalysisState(TypedDict):
    """Estado do agente de análise de dados"""
    messages: List[Any]
    dataframe: Optional[pd.DataFrame]
    dataframe_info: Optional[Dict]
    analysis_history: List[Dict]
    current_question: Optional[str]
    generated_code: Optional[str]
    execution_result: Optional[Any]
    chart_paths: List[str]
    conclusions: List[str]

class DataAnalysisAgent:
    """Agente principal para análise exploratória de dados"""
    
    def __init__(self, openai_api_key: str):
        self.llm = ChatOpenAI(
            model="gpt-4.1-mini",
            api_key=openai_api_key,
            temperature=0.1
        )
        self.chart_counter = 0
        self.output_dir = "/tmp/charts"
        os.makedirs(self.output_dir, exist_ok=True)
        
    def load_csv(self, file_path: str) -> Tuple[pd.DataFrame, Dict]:
        """Carrega arquivo CSV e extrai informações básicas"""
        try:
            df = pd.read_csv(file_path)
            
            # Extrair informações do dataframe
            info = {
                'shape': df.shape,
                'columns': list(df.columns),
                'dtypes': df.dtypes.to_dict(),
                'null_counts': df.isnull().sum().to_dict(),
                'memory_usage': df.memory_usage(deep=True).sum(),
                'sample_data': df.head().to_dict('records')
            }
            
            # Adicionar estatísticas descritivas para colunas numéricas
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                info['numeric_stats'] = df[numeric_cols].describe().to_dict()
            
            # Adicionar informações sobre colunas categóricas
            categorical_cols = df.select_dtypes(include=['object']).columns
            if len(categorical_cols) > 0:
                info['categorical_info'] = {}
                for col in categorical_cols:
                    info['categorical_info'][col] = {
                        'unique_count': df[col].nunique(),
                        'top_values': df[col].value_counts().head().to_dict()
                    }
            
            return df, info
            
        except Exception as e:
            raise Exception(f"Erro ao carregar CSV: {str(e)}")
    
    def execute_analysis_code(self, code: str, df: pd.DataFrame) -> Dict[str, Any]:
        """Executa código Python para análise de dados"""
        try:
            # Preparar ambiente de execução
            local_vars = {
                'df': df,
                'pd': pd,
                'np': np,
                'plt': plt,
                'sns': sns,
                'px': px,
                'go': go,
                'make_subplots': make_subplots
            }
            
            # Capturar saída
            old_stdout = io.StringIO()
            
            # Executar código
            exec(code, {"__builtins__": {}}, local_vars)
            
            result = {
                'success': True,
                'output': old_stdout.getvalue(),
                'variables': {}
            }
            
            # Capturar variáveis criadas
            for key, value in local_vars.items():
                if key not in ['df', 'pd', 'np', 'plt', 'sns', 'px', 'go', 'make_subplots']:
                    if isinstance(value, (str, int, float, bool, list, dict)):
                        result['variables'][key] = value
                    elif isinstance(value, pd.DataFrame):
                        result['variables'][key] = {
                            'type': 'DataFrame',
                            'shape': value.shape,
                            'head': value.head().to_dict('records')
                        }
                    elif hasattr(value, '__str__'):
                        result['variables'][key] = str(value)
            
            return result
            
        except Exception as e:
            return {
                'success': False,
                'error': str(e),
                'output': '',
                'variables': {}
            }
    
    def generate_analysis_code(self, question: str, df_info: Dict) -> str:
        """Gera código Python para responder à pergunta sobre os dados"""
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", """Você é um especialista em análise de dados. Gere código Python para responder à pergunta do usuário sobre o dataset.

INFORMAÇÕES DO DATASET:
- Formato: {shape}
- Colunas: {columns}
- Tipos de dados: {dtypes}
- Valores nulos: {null_counts}

INSTRUÇÕES:
1. Use apenas pandas (pd), numpy (np), matplotlib.pyplot (plt), seaborn (sns), plotly.express (px)
2. O dataframe já está carregado como 'df'
3. Para gráficos matplotlib/seaborn, use plt.savefig('/tmp/charts/chart_X.png', dpi=300, bbox_inches='tight')
4. Para gráficos plotly, use fig.write_html('/tmp/charts/chart_X.html')
5. Substitua X por um número incremental
6. Sempre inclua print() para mostrar resultados textuais
7. Para análises estatísticas, mostre valores numéricos relevantes
8. Seja conciso mas informativo

PERGUNTA: {question}

Gere apenas o código Python, sem explicações adicionais:"""),
            ("human", "{question}")
        ])
        
        response = self.llm.invoke(
            prompt.format_messages(
                shape=df_info['shape'],
                columns=df_info['columns'],
                dtypes=df_info['dtypes'],
                null_counts=df_info['null_counts'],
                question=question
            )
        )
        
        # Extrair apenas o código Python
        code = response.content.strip()
        if code.startswith("```python"):
            code = code[9:]
        if code.endswith("```"):
            code = code[:-3]
        
        return code.strip()
    
    def interpret_results(self, question: str, code: str, result: Dict, df_info: Dict) -> str:
        """Interpreta os resultados da análise e gera resposta em linguagem natural"""
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", """Você é um analista de dados experiente. Interprete os resultados da análise e forneça uma resposta clara e informativa.

CONTEXTO:
- Pergunta original: {question}
- Código executado: {code}
- Resultado da execução: {result}
- Informações do dataset: {df_info}

INSTRUÇÕES:
1. Forneça uma resposta clara e direta à pergunta
2. Inclua números e estatísticas relevantes
3. Mencione se gráficos foram gerados
4. Destaque insights importantes
5. Use linguagem acessível mas técnica
6. Seja conciso mas completo

Resposta:"""),
            ("human", "Interprete os resultados da análise.")
        ])
        
        response = self.llm.invoke(
            prompt.format_messages(
                question=question,
                code=code,
                result=str(result),
                df_info=str(df_info)
            )
        )
        
        return response.content.strip()
    
    def generate_conclusions(self, analysis_history: List[Dict]) -> str:
        """Gera conclusões baseadas no histórico de análises"""
        
        if not analysis_history:
            return "Nenhuma análise foi realizada ainda."
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", """Você é um cientista de dados sênior. Analise o histórico de análises realizadas e gere conclusões abrangentes sobre o dataset.

HISTÓRICO DE ANÁLISES:
{history}

INSTRUÇÕES:
1. Identifique padrões e tendências principais
2. Destaque descobertas mais importantes
3. Mencione limitações ou áreas que precisam de mais investigação
4. Forneça recomendações baseadas nos dados
5. Organize as conclusões de forma lógica
6. Use linguagem técnica mas acessível

Conclusões:"""),
            ("human", "Gere conclusões baseadas nas análises realizadas.")
        ])
        
        history_text = "\n".join([
            f"Pergunta: {item['question']}\nResposta: {item['response']}\n"
            for item in analysis_history
        ])
        
        response = self.llm.invoke(
            prompt.format_messages(history=history_text)
        )
        
        return response.content.strip()
    
    def create_workflow(self) -> StateGraph:
        """Cria o workflow do agente usando LangGraph"""
        
        def process_question(state: DataAnalysisState) -> DataAnalysisState:
            """Processa a pergunta do usuário"""
            if not state.get('current_question'):
                return state
            
            question = state['current_question']
            df_info = state.get('dataframe_info', {})
            
            # Gerar código de análise
            code = self.generate_analysis_code(question, df_info)
            state['generated_code'] = code
            
            return state
        
        def execute_analysis(state: DataAnalysisState) -> DataAnalysisState:
            """Executa a análise gerada"""
            if not state.get('generated_code') or state.get('dataframe') is None:
                return state
            
            df = state['dataframe']
            code = state['generated_code']
            
            # Executar código
            result = self.execute_analysis_code(code, df)
            state['execution_result'] = result
            
            return state
        
        def generate_response(state: DataAnalysisState) -> DataAnalysisState:
            """Gera resposta final para o usuário"""
            if not state.get('execution_result'):
                return state
            
            question = state['current_question']
            code = state['generated_code']
            result = state['execution_result']
            df_info = state['dataframe_info']
            
            # Interpretar resultados
            response = self.interpret_results(question, code, result, df_info)
            
            # Adicionar ao histórico
            analysis_item = {
                'question': question,
                'code': code,
                'result': result,
                'response': response
            }
            
            if 'analysis_history' not in state:
                state['analysis_history'] = []
            state['analysis_history'].append(analysis_item)
            
            # Adicionar mensagem de resposta
            if 'messages' not in state:
                state['messages'] = []
            state['messages'].append(HumanMessage(content=response))
            
            return state
        
        # Criar grafo
        workflow = StateGraph(DataAnalysisState)
        
        # Adicionar nós
        workflow.add_node("process_question", process_question)
        workflow.add_node("execute_analysis", execute_analysis)
        workflow.add_node("generate_response", generate_response)
        
        # Definir fluxo
        workflow.set_entry_point("process_question")
        workflow.add_edge("process_question", "execute_analysis")
        workflow.add_edge("execute_analysis", "generate_response")
        workflow.add_edge("generate_response", END)
        
        return workflow.compile()
    
    def analyze_question(self, question: str, df: pd.DataFrame, df_info: Dict, 
                        analysis_history: List[Dict] = None) -> Dict[str, Any]:
        """Analisa uma pergunta sobre o dataset"""
        
        if analysis_history is None:
            analysis_history = []
        
        # Criar estado inicial
        initial_state = DataAnalysisState(
            messages=[],
            dataframe=df,
            dataframe_info=df_info,
            analysis_history=analysis_history,
            current_question=question,
            generated_code=None,
            execution_result=None,
            chart_paths=[],
            conclusions=[]
        )
        
        # Executar workflow
        workflow = self.create_workflow()
        final_state = workflow.invoke(initial_state)
        
        return {
            'response': final_state['messages'][-1].content if final_state['messages'] else "Erro na análise",
            'code': final_state.get('generated_code', ''),
            'execution_result': final_state.get('execution_result', {}),
            'analysis_history': final_state.get('analysis_history', [])
        }

# Função auxiliar para criar instância do agente
def create_agent(openai_api_key: str) -> DataAnalysisAgent:
    """Cria uma instância do agente de análise de dados"""
    return DataAnalysisAgent(openai_api_key)
