from sklearn.model_selection import GroupShuffleSplit
from ChatGPT import ChatGPT

class ChatGPTFewShotSuica(ChatGPT):
  

    # Adiciona as linhas que serão classificadas
    def add_lines(self,row, str_registros):
        linha = f"""{row['Bid_value']},{row['Consortium']},{row['Tender']},{row['Date']},{row['Winner']},{row['Number_bids']},{row['CV']},{row['SPD']},{row['DIFFP']},{row['RD']},{row['KURT']},{row['SKEW']},{row['KSTEST']}"""

        return str_registros + linha 
    
    
    def cria_prompt(self, primeiro , exemplos_conluio, num_prompt):

        # Verifica a quantidade de registros que está sendo enviada em cada prompt, pois
        # no último prompt estava acontecendo de a mensagem para indicar para o LLM uma quantidade de registros
        # maior do que realmente estava sendo enviada.   
        if (num_prompt * self.qtd_registros) <= len(self.X_test):
            num_reg_msg = self.qtd_registros
        else:
            num_reg_msg = len(self.X_test) - ((num_prompt-1) * self.qtd_registros)

        prompts = []
        # Primeiro adiciona os exemplos
        prompts.append ("Considere um dataframe que contém os seguintes campos: 'Bid_value', 'Consortium', 'Tender', 'Date', 'Winner', 'Number_bids', 'CV', 'SPD', 'DIFFP', 'RD', 'KURT', 'SKEW' e 'KSTEST'.")
        prompts.append(f""" A seguir são apresentadas {self.qtd_exemplos} linhas desse dataframe que são exemplos de situação de conluio.
        {exemplos_conluio} \n""")
        
        df = self.X_test.iloc[primeiro:primeiro + self.qtd_registros]
        str_registros = ""
        # Adiciona os registros que serão avaliados            
        s = df.apply(self.add_lines, axis=1, str_registros=str_registros)  
        registros_para_avaliacao = s.str.cat(sep='\n')
        prompts.append(f"""Baseado nessas informações, avalie se os {num_reg_msg} registros apresentados a seguir são situações de conluio. \n
        {registros_para_avaliacao}""")

        # Informa o que o LLM tem que fazer
        prompts.append(f"""\n\n Responda '0' ou '1' para cada um dos {num_reg_msg}, sendo 0 para não e 1 para sim. Use ',' como separador.  Exemplo do formato da resposta: '1,1,0'. 
                       Atenção à quantidade de registros enviados para análise não inclua na resposta nenhum texto além dos 0 e 1."""
                       )
        
        return prompts

    def salva_prompt(self, prompt, num_arquivo, rodada):
        # Salva o prompt para avaliação posterior
        with open(f"./prompts/ChatGPT/ChatGPT_FewShot_suica_T{self.num_teste}_R{rodada}_P{num_arquivo}.txt","w", encoding="utf-8") as file:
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

        dados = self.carrega_dados('Suíça Ticino')
    
        
        for i in range(1,self.qtd_rodadas+1):

            print(f'Iniciando rodada {i}')
            # Divide os dados em treino e teste
            X = dados.drop(columns=['Collusive_competitor'])
            y = dados['Collusive_competitor']

            # random_state = i garante que cada rodada terá um conjunto de dados de teste diferente e
            # também garante a reprodutibilidade

            groups = dados["Tender"]   # o ID do pregão

            # === Separa o TESTE ===
            gss_test = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=i)
            idx_train_val, idx_test = next(gss_test.split(X, y, groups=groups))


            # Dados temporários (80%)
            self.X_train = X.iloc[idx_train_val]
            self.y_train = y.iloc[idx_train_val]

            # TESTE (20%)
            self.X_test = X.iloc[idx_test]
            self.y_test = y.iloc[idx_test]

            # Seleciona os exemplos que serão apresentados ao LLM
            exemplos_conluio = self.X_train[self.y_train == 1]
            exemplos_conluio = exemplos_conluio.sample(self.qtd_exemplos, random_state=17)
            exemplos_conluio 

            # Transforma em string
            str_exemplos_conluio = exemplos_conluio.to_csv(index=False, header=False, lineterminator='\n')[:-1] # Remove the last comma
            
            num_arquivo = 1
            # Para avaliar o X_test todo é necessário dividí-lo em várias requisições, pois senão
            # o modelo não responde com a quantidade correta.        
            for j in range(0,len(self.X_test),self.qtd_registros):
                prompt = self.cria_prompt(primeiro=j, exemplos_conluio= str_exemplos_conluio, num_prompt=num_arquivo)
                
                self.salva_prompt(prompt=prompt, num_arquivo=num_arquivo, rodada=i)

                # Realiza a consulta ao ChatGPT e salva a resposta                
                resposta = self.get_gpt_prediction(prompt)
                # Salva o resultado. Cria um arquivo para cada rodada
                with open(f"./respostas/ChatGPT/chatgpt_fewshot_suica_T{self.num_teste}_R{i}.txt","a"
                          , encoding="utf-8") as file:
                    file.write(resposta)
                    file.write(',') # Inclui uma vírgula senão o último campo não fica separado do primeiro da próxima chamada

                num_arquivo = num_arquivo + 1

            # Apaga a vírgula ao final da resposta do último prompt
            with open(f"respostas/ChatGPT/chatgpt_fewshot_suica_T{self.num_teste}_R{i}.txt", "r", encoding="utf-8") as f:
                content = f.read().strip()
            if content.endswith(","):
                content = content[:-1]
            with open(f"respostas/ChatGPT/chatgpt_fewshot_suica_T{self.num_teste}_R{i}.txt", "w", encoding="utf-8") as f:
                f.write(content)


            # Salva o y_test para poder avaliar o resultado depois.
            self.y_test.to_pickle(f'./pickle/y_test_chatgpt_fewshot_suica_T{self.num_teste}_R{i}.pickle')
             
            print(f'Fim da rodada {i}')


if __name__ == '__main__':

    # Histórico de testes realizados com essa versão
    # === Teste 1 === 
    #   - Dataset Suíca Ticino
    #   - 10 exemplos
    #   - 20 registros para classificação por prompt
    #   - Modelo: gpt-4o-mini-2024-07-18
    # === Teste 2 === 
    #   - Dataset Suíca Ticino
    #   - 10 exemplos
    #   - 20 registros para classificação por prompt
    #   - Modelo: o4-mini-2025-04-16
    # === Teste 3 === 
    #   - Dataset Suíca Ticino
    #   - 100 exemplos
    #   - 20 registros para classificação por prompt
    #   - Modelo: gpt-4o-mini-2024-07-18
    # === Teste 4 === 
    #   - Dataset Suíca Ticino
    #   - 100 exemplos
    #   - 20 registros para classificação por prompt
    #   - Modelo: o4-mini-2025-04-16
    avaliador = ChatGPTFewShotSuica(qtd_rodadas=1, qtd_registros=20, model='o4-mini-2025-04-16',
                                     num_teste=4, qtd_exemplos=100)
    avaliador.executa()
    

