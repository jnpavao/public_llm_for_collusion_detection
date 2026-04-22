
from sklearn.metrics import  classification_report
from sklearn.model_selection import train_test_split
from ChatGPT import ChatGPT

class ChatGPTFewShotBrasil(ChatGPT):
  

    # Adiciona as linhas que serão classificadas
    def add_lines(self,row, str_registros):
        linha = f"""{row['Tender']},{row['Bid']},{row['Competitors']},{row['Bid_value']},{row['Difference Bid/PTE']},{row['Date']},{row['Site']},{row['Brazilian State']},{row['Pre-Tender Estimate (PTE)']},{row['Number_bids']},{row['Winner']},{row['CV']},{row['SPD']},{row['DIFFP']},{row['RD']},{row['KURT']},{row['SKEW']},{row['KSTEST']} /n.""" 

        return str_registros + linha 
    
    
    def cria_prompt(self):

        prompts = []
        # Primeiro adiciona os exemplos
        prompts.append ("Considere um dataframe que contém os seguintes campos: 'Tender', 'Bid', 'Competitors', 'Bid_value', 'Difference Bid/PTE', 'Date', 'Site', 'Brazilian State', 'Pre-Tender Estimate (PTE)', 'Number_bids', 'Winner', 'CV', 'SPD','DIFFP', 'RD', 'KURT', 'SKEW' and 'KSTEST'.")
                
        str_registros = ""
        # Adiciona os registros que serão avaliados            
        s = self.X_test.apply(self.add_lines, axis=1, str_registros=str_registros)  
        registros_para_avaliacao = s.str.cat(sep='\n')
        prompts.append(f"""A seguir, são apresentados {len(self.X_test)} registros desse dataframe. Analise os dados de licitações a seguir e determine se são situações de conluio. \n
        {registros_para_avaliacao}""")

        # Informa o que o LLM tem que fazer
        prompts.append(f"""\n\n Responda '0' ou '1' para cada um dos {len(self.X_test)}, sendo 0 para não e 1 para sim. Use ',' como separador.  Exemplo do formato da resposta: '1,1,0'. 
                       Atenção à quantidade de registros enviados para análise´e não inclua na resposta nenhum texto além dos 0 e 1."""
                       )
        
        return prompts

    def salva_prompt(self, prompt, rodada):
        # Salva o prompt para avaliação posterior
        with open(f"./prompts/finetuning_R{rodada}.txt","w", encoding="utf-8") as file:
            file.write("\n".join(prompt))
        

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
            
            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(X, y, test_size=0.2, random_state=17,
                                                                                    stratify=y)

            prompt = self.cria_prompt()
            self.imprime_qtd_tokes(prompt=prompt, rodada = i, modelo=self.model, num_arquivo=1)
            
            self.salva_prompt(prompt=prompt, rodada=i)

            # Realiza a consulta ao ChatGPT e salva a resposta                
            resposta = self.get_gpt_prediction(prompt)
            # Salva o resultado. Cria um arquivo para cada rodada
            with open(f"./respostas/finetuning_R{i}.txt","a", encoding="utf-8") as file:
                file.write(resposta)
                  
             
            print(f'Fim da rodada {i}')


if __name__ == '__main__':

    avaliador = ChatGPTFewShotBrasil(qtd_rodadas=5, qtd_registros=137, model='ft:gpt-4o-mini-2024-07-18:personal:conluio:B5zC32p6')
    avaliador.executa()
    

