
from sklearn.model_selection import train_test_split
from ChatGPT import ChatGPT

class TesteFineTuning(ChatGPT):
    def __init__(self, qtd_rodadas, qtd_registros, model, num_teste):
        super().__init__(qtd_rodadas, qtd_registros, model)
        self.num_teste = num_teste

    # Adiciona as linhas que serão classificadas
    def add_lines(self,row, str_registros):
        linha = f"""{row['Tender']},{row['Bid']},{row['Competitors']},{row['Bid_value']},{row['Difference Bid/PTE']},{row['Date']},{row['Site']},{row['Brazilian State']},{row['Pre-Tender Estimate (PTE)']},{row['Number_bids']},{row['Winner']},{row['CV']},{row['SPD']},{row['DIFFP']},{row['RD']},{row['KURT']},{row['SKEW']},{row['KSTEST']} /n.""" 

        return str_registros + linha 
    
    
    def cria_prompt(self, linha):

        prompt = f""" Os dados a seguir são de uma linha de uma dataframe que contém informações sobre licitações. Analise se esse registro caracteriza uma situação de conluio.
        {linha} \n"""
        prompt = prompt + f"""Responda 0 para não e 1 para sim. \n"""
        return prompt
    
    def salva_prompt(self, prompt, rodada):
        # Salva o prompt para avaliação posterior
        with open(f"./prompts/finetuning_v2_t{self.num_teste}_R{rodada}.txt","a", encoding="utf-8") as file:
            file.write(prompt)
        

    def get_gpt_prediction(self,prompt):
       
        try:
            response = self.client.chat.completions.create(
                model = self.model, 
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
            
            # Define a mesma semente utilizada na divisão feita para selecionar os dados usados no fine-tuning
            # Isso garante que nenhum registro utilizado no treinamento será usado agora no teste.
            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(X, y, test_size=0.2, random_state=17,
                                                                                    stratify=y)

            # Envia uma linha por vez para o GPT analisar
            for row in self.X_test.itertuples(index=False, name=None):
                linha = ",".join(map(str, row))
                prompt = self.cria_prompt(linha)
                self.imprime_qtd_tokes(prompt=prompt, rodada = i, modelo=self.model)
                self.salva_prompt(prompt=prompt, rodada=i)
                # Realiza a consulta ao ChatGPT e salva a resposta                
                resposta = self.get_gpt_prediction(prompt)
                # Salva o resultado. Cria um arquivo para cada rodada
                with open(f"./respostas/finetuning_v2_t{self.num_teste}_R{i}.txt","a", encoding="utf-8") as file:
                    file.write(resposta)
                    file.write(',')
        
                  
            # Apaga a vírgula ao final da resposta do último prompt
            with open(f"respostas/finetuning_v2_t{self.num_teste}_R{i}.txt", "r", encoding="utf-8") as f:
                content = f.read().strip()
            if content.endswith(","):
                content = content[:-1]
            with open(f"respostas/finetuning_v2_t{self.num_teste}_R{i}.txt", "w", encoding="utf-8") as f:
                f.write(content)

            print(f'Fim da rodada {i}')


if __name__ == '__main__':

    # Teste 1: ft:gpt-4o-mini-2024-07-18:personal:conluio:B5zC32p6
    # Teste 2: ft:gpt-4o-mini-2024-07-18:personal:conluio-v2:B6LOUePE
    avaliador = TesteFineTuning(qtd_rodadas=3, qtd_registros=137, 
                                model='ft:gpt-4o-mini-2024-07-18:personal:conluio-v2:B6LOUePE',
                                num_teste=2)
    avaliador.executa()
    

