import pandas as pd
import openai
from dotenv import load_dotenv
import os
from sklearn.metrics import  classification_report
from sklearn.model_selection import train_test_split
import tiktoken
import sys

class ChatGPTFewShotBrasil:
    def __init__(self, qtd_rodadas, qtd_registros):
        self.qtd_rodadas = qtd_rodadas
        self.qtd_registros = qtd_registros
        self.configura_api()

    def carrega_dados(self,dataset):
        if dataset == 'Brasil':
            dtype_dict = {'Collusive_competitor': 'int'}
            dados = pd.read_csv('./dados/DB_Collusion_Brazil_processed.csv', dtype=dtype_dict) 
        return dados
    
    def configura_api(self):
        # Configura a API da OPENAI
        load_dotenv()
        self.client = openai.OpenAI(api_key = os.getenv('OPENAI_API_KEY'))

    # Adiciona as linhas que serão classificadas
    def add_lines(self,row, str_registros):
        linha = f"""{row['Tender']},{row['Bid']},{row['Competitors']},{row['Bid_value']},{row['Difference Bid/PTE']},{row['Date']},{row['Site']},{row['Brazilian State']},{row['Pre-Tender Estimate (PTE)']},{row['Number_bids']},{row['Winner']},{row['CV']},{row['SPD']},{row['DIFFP']},{row['RD']},{row['KURT']},{row['SKEW']},{row['KSTEST']} /n.""" 

        return str_registros + linha 
    
    def imprime_qtd_tokes(self, prompt, num_arquivo, rodada):
        # Verifica a  quantidade de tokes da mensagem
        model_name = "gpt-3.5-turbo"
        encoding = tiktoken.encoding_for_model(model_name)
        print(f'Rodada {rodada}, Número de tokens do prompt {num_arquivo}: {len(encoding.encode(prompt))}')

    def cria_prompt(self, primeiro , exemplos_conluio, num_prompt):

        # Verifica a quantidade de registros que está sendo enviada em cada prompt, pois
        # no último prompt estava acontecendo de a mensagem para indicar para o LLM uma quantidade de registros
        # maior do que realmente estava sendo enviada.   
        if (num_prompt * self.qtd_registros) <= len(self.X_test):
            num_reg_msg = self.qtd_registros
        else:
            num_reg_msg = len(self.X_test) - ((num_prompt-1) * self.qtd_registros)

        # Primeiro adiciona os exemplos
        prompt = f""" Considere um dataframe que contém os seguintes campos: 'Tender', 'Bid', 'Competitors', 'Bid_value', 'Difference Bid/PTE', 'Date', 'Site', 'Brazilian State', 'Pre-Tender Estimate (PTE)', 'Number_bids', 'Winner', 'CV', 'SPD','DIFFP', 'RD', 'KURT', 'SKEW' and 'KSTEST'.
        A seguir são apresentadas 10 linhas desse dataframe que são exemplos de situação de conluio.
                
        {exemplos_conluio}

        Baseado nessas informações, avalie se os {num_reg_msg} registros a seguir são situações de conluio. \n"""

        df = self.X_test.iloc[primeiro:primeiro + self.qtd_registros]
        str_registros = ""
        # Adiciona os registros que serão avaliados            
        s = df.apply(self.add_lines, axis=1, str_registros=str_registros)  
        registros_para_avaliacao = s.str.cat(sep='\n')


        prompt = prompt + registros_para_avaliacao

        # Informa o que o LLM tem que fazer
        instrucao = f"\n\n Responda 'Sim' ou 'Não' para cada um dos {num_reg_msg} usando ',' como separador. Por exemplo: Sim,Sim,Não"
        prompt = prompt + instrucao

        return prompt

    def salva_prompt(self, prompt, num_arquivo, rodada):
        # Salva o prompt para avaliação posterior
        with open(f"./prompts/ChatGPT_FewShot_R{rodada}_P{num_arquivo}.txt","w", encoding="utf-8") as file:
            file.write(prompt)
        num_arquivo = num_arquivo + 1

    def get_gpt_prediction(self,prompt):
        try:
            response = self.client.chat.completions.create(
                model = 'gpt-3.5-turbo',
                messages = [{'role':'user', 'content': prompt}])
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f'Erro: {e}')
            return None

    def executa(self):

        dados = self.carrega_dados('Brasil')
    
        
        for i in range(1,self.qtd_rodadas+1):

            print(f'Iniciando rodada {i}')
            # Divide os dados em treino e teste
            X = dados.drop(columns=['Collusive_competitor','Collusive_competitor_original'])
            y = dados['Collusive_competitor']
            # random_state = i garante que cada rodada terá um conjunto de dados de teste diferente e 
            # também garante a reprodutibilidade
            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(X, y, test_size=0.2, random_state=i,
                                                                                    stratify=y)

            # Seleciona os exemplos que serão apresentados ao LLM
            exemplos_conluio = self.X_train[self.y_train == 1]
            exemplos_conluio = exemplos_conluio.sample(10, random_state=17)
            exemplos_conluio 

            # Transforma em string
            str_exemplos_conluio = exemplos_conluio.to_csv(index=False, header=False, lineterminator='\n')[:-1] # Remove the last comma
            
            num_arquivo = 1
            # Para avaliar o X_test todo é necessário dividí-lo em várias requisições, pois senão
            # fica maior do que a quantidade de máxima de tokes aceitos pelo ChatGPT 3.5         
            for j in range(0,len(self.X_test),self.qtd_registros):
                prompt = self.cria_prompt(primeiro=j, exemplos_conluio= str_exemplos_conluio, num_prompt=num_arquivo)
                #self.imprime_qtd_tokes(prompt=prompt, num_arquivo = num_arquivo, rodada = i)
                
                self.salva_prompt(prompt=prompt, num_arquivo=num_arquivo, rodada=i)

                # Realiza a consulta ao ChatGPT e salva a resposta                
                resposta = self.get_gpt_prediction(prompt)
                # Salva o resultado. Cria um arquivo para cada rodada
                with open(f"./respostas/chatgpt_fewshot_brasil_R{i}.txt","a", encoding="utf-8") as file:
                    file.write(resposta)
                    file.write(',') # Inclui uma vírgula senão o último campo não fica separado do primeiro da próxima chamada

                # Salva o y_test para poder avaliar o resultado depois.
                self.y_test.to_pickle(f'./pickle/y_test_chatgpt_fewshot_brasil_R{i}.pickle')

                num_arquivo = num_arquivo + 1
                
            print(f'Fim da rodada {i}')


if __name__ == '__main__':

    avaliador = ChatGPTFewShotBrasil(qtd_rodadas=5, qtd_registros=20)
    avaliador.executa()
    

