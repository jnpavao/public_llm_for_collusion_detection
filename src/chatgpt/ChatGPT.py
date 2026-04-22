import openai
import pandas as pd
from dotenv import load_dotenv
import tiktoken
import os
import httpx

class ChatGPT:
    def __init__(self, qtd_rodadas, qtd_registros, model, num_teste = None, qtd_exemplos=None):
        self.qtd_rodadas = qtd_rodadas
        self.qtd_registros = qtd_registros
        self.model = model
        self.num_teste = num_teste
        self.qtd_exemplos = qtd_exemplos
        self.configura_api()

    def carrega_dados(self,dataset):
        if dataset == 'Brasil':
            dtype_dict = {'Collusive_competitor': 'int'}
            dados = pd.read_csv('./dados/DB_Collusion_Brazil_processed.csv', dtype=dtype_dict)
        elif  dataset == 'US':
            dtype_dict = {'Collusive_competitor': 'int'}
            dados = pd.read_csv('./dados/DB_Collusion_America_processed.csv', dtype=dtype_dict)
        elif  dataset == 'Suíça Ticino':
            dtype_dict = {'Collusive_competitor': 'int'}
            dados = pd.read_csv('./dados/DB_Collusion_Switzerland_Ticino_processed.csv', dtype=dtype_dict) 
        return dados
    
    def configura_api(self):
        # Configura a API da OPENAI
        load_dotenv()
        # A parâmetro http_client=httpx.Client(verify=False) foi inserido, pois está dando erro
        # na conexão por causa do proxy do tribunal.
        self.client = openai.OpenAI(api_key = os.getenv('OPENAI_API_KEY'),http_client=httpx.Client(verify=False))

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
    
    def add_lines_us_json(self,row):
        return { "Tender": row[0],
                "Date": row[1],
                "Competitors": row[2],
                "Bid_value_without_inflation": row[3],
                "Winner": row[4],
                "Bid_value": row[5],
                "Bid_value_inflation_raw_milk_price_adjusted_bid": row[6],
                "Number_bids": row[7],
                "CV": row[8],
                "SPD": row[9],
                "DIFFP": row[10],
                "RD": row[11],
                "KURT": row[12],
                "SKEW": row[13],
                "KSTEST": row[14]
                }
    
    def add_lines_suica_ticino(self,row):
        return { "Bid_value": row[0],
                "Consortium": row[1],
                "Tender": row[2],
                "Date": row[3],
                "Winner": row[4],
                "Number_bids": row[5],
                "CV": row[6],
                "SPD": row[7],
                "DIFFP": row[8],
                "RD": row[9],
                "KURT": row[10],
                "SKEW": row[11],
                "KSTEST": row[12]
                }
