
from sklearn.model_selection import train_test_split
from ChatGPT import ChatGPT
import json

class ChatGPTFewShotBrasil(ChatGPT):
  

    # Adiciona as linhas que serão classificadas
    def add_lines(self,row):
        
        return {"Tender": row['Tender'],
                "Bid": row['Bid'],
                "Competitors": row['Competitors'],
                "Bid_value": row['Bid_value'],
                "Difference_Bid_PTE": row['Difference Bid/PTE'],
                "Date": row['Date'],
                "Site": row['Site'],
                "Brazilian_State": row['Brazilian State'],
                "Pre_Tender_Estimate_PTE": row['Pre-Tender Estimate (PTE)'],
                "Number_bids": row['Number_bids'],
                "Winner": row['Winner'],
                "CV": row['CV'],
                "SPD": row['SPD'],
                "DIFFP": row['DIFFP'],
                "RD": row['RD'],
                "KURT": row['KURT'],
                "SKEW": row['SKEW'],
                "KSTEST": row['KSTEST']
                }
    
    
    def cria_prompt(self, primeiro, num_prompt):

        # Verifica a quantidade de registros que está sendo enviada em cada prompt, pois
        # no último prompt estava acontecendo de a mensagem para indicar para o LLM uma quantidade de registros
        # maior do que realmente estava sendo enviada.   
        if (num_prompt * self.qtd_registros) <= len(self.X_test):
            num_reg_msg = self.qtd_registros
        else:
            num_reg_msg = len(self.X_test) - ((num_prompt-1) * self.qtd_registros)

        prompts = []
        # Primeiro adiciona os exemplos
        exemplos_conluio = self.X_train[self.y_train == 1].sample(self.qtd_exemplos, random_state=17)
        json_exemplos = exemplos_conluio.apply(self.add_lines, axis=1).tolist()
        prompts.append ("Considere um JSON que contém registros de um dataframe que possui dados de licitação")
        prompts.append(f""" **Exemplos** 
        A seguir são apresentadas {self.qtd_exemplos} linhas desse JSON que são exemplos de situação de conluio.
        {json.dumps(json_exemplos, indent=4, ensure_ascii=False)} \n""")
        
        df = self.X_test.iloc[primeiro:primeiro + self.qtd_registros]
        # Adiciona os registros que serão avaliados            
        registros_json  = df.apply(self.add_lines, axis=1).tolist()  
        prompts.append(f""" **Instruções**
        Baseado nessas informações, avalie se os {num_reg_msg} registros apresentados a seguir são situações de conluio. \n
        {json.dumps(registros_json, indent=4, ensure_ascii=False)}""")

        # Informa o que o LLM tem que fazer
        prompts.append(f"""\n\n Responda 0 para não ou 1 para sim para cada um dos **{num_reg_msg}** registros. Use ',' como separador.  Exemplo do formato da resposta: '1,1,0'. 
                       Atenção à quantidade de registros enviados para análise, estou enviando **{num_reg_msg}**. Não responda mais do que essa quantidade.
                       Além disso, não inclua na resposta nenhum texto além de 0 e 1."""
                       )
        
        return prompts

    def salva_prompt(self, prompt, num_arquivo, rodada):
        # Salva o prompt para avaliação posterior
        with open(f"./prompts/ChatGPT_FewShot_v4_T{self.num_teste}_R{rodada}_P{num_arquivo}.txt","w", encoding="utf-8") as file:
            file.write("\n".join(prompt))
        num_arquivo = num_arquivo + 1

    def get_gpt_prediction(self,prompts):

        mensagens=[{'role':'system', 'content': 'Você é um modelo de identificação de conluio em licitações.'}]
        for msg in prompts:
            mensagens.append({'role':'user', 'content': msg})
        try:
            response = self.client.chat.completions.create(model = self.model, messages = mensagens)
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

            num_arquivo = 1
            # Para avaliar o X_test todo pode ser necessário dividí-lo em várias requisições, pois senão
            # fica maior do que a quantidade de máxima de tokes aceitos pelo modelo.     
            for j in range(0,len(self.X_test),self.qtd_registros):
                prompt = self.cria_prompt(primeiro=j, num_prompt=num_arquivo)
                #self.imprime_qtd_tokes(prompt=prompt, num_arquivo = num_arquivo, rodada = i, modelo=self.model)
                
                self.salva_prompt(prompt=prompt, num_arquivo=num_arquivo, rodada=i)
                # Realiza a consulta ao ChatGPT e salva a resposta                
                resposta = self.get_gpt_prediction(prompt)
                # Salva o resultado. Cria um arquivo para cada rodada
                with open(f"./respostas/chatgpt_fewshot_brasil_v4_T{self.num_teste}_R{i}.txt","a", encoding="utf-8") as file:
                    file.write(resposta)
                    file.write(',') # Inclui uma vírgula senão o último campo não fica separado do primeiro da próxima chamada

                num_arquivo = num_arquivo + 1

            # Apaga a vírgula ao final da resposta do último prompt
            with open(f"respostas/chatgpt_fewshot_brasil_v4_T{self.num_teste}_R{i}.txt", "r", encoding="utf-8") as f:
                content = f.read().strip()
            if content.endswith(","):
                content = content[:-1]
            with open(f"respostas/chatgpt_fewshot_brasil_v4_T{self.num_teste}_R{i}.txt", "w", encoding="utf-8") as f:
                f.write(content)


            # Salva o y_test para poder avaliar o resultado depois.
            self.y_test.to_pickle(f'./pickle/y_test_chatgpt_fewshot_brasil_v4_T{self.num_teste}_R{i}.pickle')
             
            print(f'Fim da rodada {i}')


if __name__ == '__main__':

    # === Teste 1 === 
    #   - Dataset Brasil
    #   - 20 registros para classificação por prompt
    #   - Modelo: gpt-4o-mini-2024-07-18
    # === Teste 2 === 
    #   - Dataset Brasil
    #   - 20 registros para classificação por prompt
    #   - Modelo: o4-mini-2025-04-16
    avaliador = ChatGPTFewShotBrasil(qtd_rodadas=5, qtd_registros=20, model='o4-mini-2025-04-16',
                                     num_teste=2, qtd_exemplos=10)
    avaliador.executa()
    

