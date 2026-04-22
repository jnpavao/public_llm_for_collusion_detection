from ChatGPT import ChatGPT
import json
import pandas as pd

class TesteFineTuning(ChatGPT):
    def __init__(self, qtd_rodadas, model, num_teste, versao_ft, qtd_registros=None ):
        super().__init__(qtd_rodadas, qtd_registros, model)
        self.num_teste = num_teste
        self.versao_ft = versao_ft

      
    
    def cria_prompt(self, linha):

        prompt = f""" Os dados a seguir, no formato JSON, são de uma linha licitação. Analise se esse registro caracteriza uma situação de conluio.
        {linha} \n"""
        prompt = prompt + f"""Responda 0 para não e 1 para sim. \n"""
        return prompt
    
    def salva_prompt(self, prompt, rodada):
        # Salva o prompt para avaliação posterior
        with open(f"./prompts/ChatGPT/finetuning_v{self.versao_ft}_T{self.num_teste}_R{rodada}.txt","a", encoding="utf-8") as file:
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
            
            # Carrega o X_test para obter os dados que serão enviados no prompt
            self.X_test = pd.read_pickle(f'pickle/finetuning_chatgpt_v{self.versao_ft}_X_test.pickle')
            
            r = 1
            # Envia uma linha por vez para o GPT analisar
            for row in self.X_test.itertuples(index=False, name=None):
                print(f'Registro {r}')
                linha = self.add_lines_brasil_json(row)
                prompt = self.cria_prompt({json.dumps(linha, indent=4, ensure_ascii=False)})
                #self.imprime_qtd_tokes(prompt=prompt, rodada = i, modelo=self.model)
                self.salva_prompt(prompt=prompt, rodada=i)
                # Realiza a consulta ao ChatGPT e salva a resposta                
                resposta = self.get_gpt_prediction(prompt)
                # Salva o resultado. Cria um arquivo para cada rodada
                with open(f"./respostas/ChatGPT/finetuning_v{self.versao_ft}_t{self.num_teste}_R{i}.txt","a", encoding="utf-8") as file:
                    file.write(resposta)
                    file.write(',')
                r = r + 1
                  
            # Apaga a vírgula ao final da resposta do último prompt
            with open(f"respostas/ChatGPT/finetuning_v{self.versao_ft}_T{self.num_teste}_R{i}.txt", "r", encoding="utf-8") as f:
                content = f.read().strip()
            if content.endswith(","):
                content = content[:-1]
            with open(f"respostas/ChatGPT/finetuning_v{self.versao_ft}_T{self.num_teste}_R{i}.txt", "w", encoding="utf-8") as f:
                f.write(content)

            print(f'Fim da rodada {i}')


if __name__ == '__main__':

    # Teste 1: ft:gpt-4o-mini-2024-07-18:personal:conluio:B5zC32p6
    # Teste 2: ft:gpt-4o-mini-2024-07-18:personal:conluio-v2:B6LOUePE
    # Teste 3: ft:gpt-4o-mini-2024-07-18:personal:conluio-v3:B7QFDZT0
    # V4 Teste 1: ft:gpt-4o-mini-2024-07-18:personal:conluio-v4:BInxgw4d
    # V6 Teste 1: ft:gpt-4o-mini-2024-07-18:personal:conluio-v6:Byh5jipZ
    # V7 Teste 1: ft:gpt-4o-mini-2024-07-18:personal:conluio-v7:Byi3cpWu
    # V15: ft:gpt-4o-mini-2024-07-18:personal:conluio-v15:CXScaGgZ
    # V18: ft:gpt-4o-mini-2024-07-18:personal:conluio-v18:CYcRZSxO
    # V19: ft:gpt-4o-mini-2024-07-18:personal:conluio-v19:CXXPNNMW
    # V20: ft:gpt-4o-mini-2024-07-18:personal:conluio-v20:CXYBC4DB
    # V21: ft:gpt-4o-mini-2024-07-18:personal:conluio-v21:CXYCFngR
    # V22: ft:gpt-4o-mini-2024-07-18:personal:conluio-v22:CXYHrGOJ
    # V23: ft:gpt-4o-mini-2024-07-18:personal:conluio-v23:CXYK9vb8

    # v34: ft:gpt-4o-mini-2024-07-18:personal:conluio-v34:CfqkJt5b
    # v35: ft:gpt-4o-mini-2024-07-18:personal:conluio-v35:Cfqkvn3m
    # v36: ft:gpt-4o-mini-2024-07-18:personal:conluio-v36:Cfqmpvct
    # v37: ft:gpt-4o-mini-2024-07-18:personal:conluio-v37:CfqrmiBC
    # v38: ft:gpt-4o-mini-2024-07-18:personal:conluio-v38:CfqoFbJk
    # v39: ft:gpt-4o-mini-2024-07-18:personal:conluio-v39:CfsVL9e1
    # v40: ft:gpt-4o-mini-2024-07-18:personal:conluio-v40:CfsTXiOZ
    # v41: ft:gpt-4o-mini-2024-07-18:personal:conluio-v41:CfsVNTq7
    # v42: ft:gpt-4o-mini-2024-07-18:personal:conluio-v42:CfsUd9ot
    # v43: ft:gpt-4o-mini-2024-07-18:personal:conluio-v43:Cfsi6B3k
    # v44: ft:gpt-4o-mini-2024-07-18:personal::CgFcAZtu
    # v45: ft:gpt-4o-mini-2024-07-18:personal:conluio-v45:Ci2d6dVK

    avaliador = TesteFineTuning(qtd_rodadas=1, model='ft:gpt-4o-mini-2024-07-18:personal:conluio-v45:Ci2d6dVK',
                                num_teste=1, versao_ft=45)
    avaliador.executa()
    

