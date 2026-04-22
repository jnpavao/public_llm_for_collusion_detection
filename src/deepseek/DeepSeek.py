import openai
import pandas as pd
from dotenv import load_dotenv
import tiktoken
import os

class DeepSeek:
    def __init__(self, qtd_rodadas, qtd_registros, model, num_teste, qtd_exemplos):
        self.qtd_rodadas = qtd_rodadas
        self.qtd_registros = qtd_registros # Quantidade máxima de registros para classificação por prompt
        self.model = model
        self.num_teste = num_teste
        self.qtd_exemplos = qtd_exemplos
        self.configura_api()

    def carrega_dados(self,dataset):
        if dataset == 'Brasil':
            dtype_dict = {'Collusive_competitor': 'int'}
            dados = pd.read_csv('./dados/DB_Collusion_Brazil_processed.csv', dtype=dtype_dict)
        elif  dataset == 'Estados Unidos':
            dtype_dict = {'Collusive_competitor': 'int'}
            dados = pd.read_csv('./dados/DB_Collusion_America_processed.csv', dtype=dtype_dict)
        elif dataset == 'Suíça Ticino':
            dtype_dict = {'Collusive_competitor': 'int'}
            dados = pd.read_csv('./dados/DB_Collusion_Switzerland_Ticino_processed.csv', dtype=dtype_dict)  
        return dados
    
    # Atualmente o DeepSeek utiliza a mesma biblioteca da Open AI
    def configura_api(self):
        # Configura a API da OPENAI
        load_dotenv()
        self.client = openai.OpenAI(api_key = os.getenv('DEEPSEEK_API_KEY'),
                                    base_url="https://api.deepseek.com/v1" )

    def imprime_qtd_tokes(self, prompt, rodada, modelo, num_arquivo=0):
        # Verifica a  quantidade de tokes da mensagem
        model_name = modelo
        encoding = tiktoken.encoding_for_model(model_name)
        str_prompt = "\n".join(prompt)
        if num_arquivo == 0:
            print(f'Rodada {rodada}, Número de tokens do prompt: {len(encoding.encode(str_prompt))}')
        else:    
            print(f'Rodada {rodada}, Número de tokens do prompt {num_arquivo}: {len(encoding.encode(str_prompt))}')

    def add_lines_brasil_json(self,row):
        return { "Tender": row[0],
                "Bid": row[1],
                "Competitors": row[2],
                "Bid_value": row[3],
                "Difference_Bid_PTE": row[4],
                "Date": row[5],
                "Site": row[6],
                "Brazilian_State": row[7],
                "Pre_Tender_Estimate_PTE": row[8],
                "Number_bids": row[9],
                "Winner": row[10],
                "CV": row[11],
                "SPD": row[12],
                "DIFFP": row[13],
                "RD": row[14],
                "KURT": row[15],
                "SKEW": row[16],
                "KSTEST": row[17]
                }
