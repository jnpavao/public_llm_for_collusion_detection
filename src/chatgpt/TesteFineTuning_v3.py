
from sklearn.model_selection import train_test_split
from ChatGPT import ChatGPT
import json

class TesteFineTuning(ChatGPT):
    def __init__(self, qtd_rodadas, model, num_teste, qtd_registros=None ):
        super().__init__(qtd_rodadas, qtd_registros, model)
        self.num_teste = num_teste

      
    
    def cria_prompt(self, linha):

        prompt = f""" Os dados a seguir, no formato JSON, são de uma linha licitação. Analise se esse registro caracteriza uma situação de conluio.
        {linha} \n"""
        prompt = prompt + f"""Responda 0 para não e 1 para sim. \n"""
        return prompt
    
    def salva_prompt(self, prompt, rodada):
        # Salva o prompt para avaliação posterior
        with open(f"./prompts/finetuning_v3_t{self.num_teste}_R{rodada}.txt","a", encoding="utf-8") as file:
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
                linha = self.add_lines_brasil_json(row)
                prompt = self.cria_prompt({json.dumps(linha, indent=4, ensure_ascii=False)})
                #self.imprime_qtd_tokes(prompt=prompt, rodada = i, modelo=self.model)
                self.salva_prompt(prompt=prompt, rodada=i)
                # Realiza a consulta ao ChatGPT e salva a resposta                
                resposta = self.get_gpt_prediction(prompt)
                # Salva o resultado. Cria um arquivo para cada rodada
                with open(f"./respostas/finetuning_v3_t{self.num_teste}_R{i}.txt","a", encoding="utf-8") as file:
                    file.write(resposta)
                    file.write(',')
        
                  
            # Apaga a vírgula ao final da resposta do último prompt
            with open(f"respostas/finetuning_v3_t{self.num_teste}_R{i}.txt", "r", encoding="utf-8") as f:
                content = f.read().strip()
            if content.endswith(","):
                content = content[:-1]
            with open(f"respostas/finetuning_v3_t{self.num_teste}_R{i}.txt", "w", encoding="utf-8") as f:
                f.write(content)

            print(f'Fim da rodada {i}')


if __name__ == '__main__':

    # Teste 1: ft:gpt-4o-mini-2024-07-18:personal:conluio:B5zC32p6
    # Teste 2: ft:gpt-4o-mini-2024-07-18:personal:conluio-v2:B6LOUePE
    # Teste 3: ft:gpt-4o-mini-2024-07-18:personal:conluio-v3:B7QFDZT0
    avaliador = TesteFineTuning(qtd_rodadas=5, model='ft:gpt-4o-mini-2024-07-18:personal:conluio-v3:B7QFDZT0',
                                num_teste=3)
    avaliador.executa()
    

