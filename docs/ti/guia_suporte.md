# Guia de Suporte de TI

## Como abrir um chamado

Todo atendimento de TI deve ser registrado no **helpdesk.nimbus.example** ou pelo canal **#suporte-ti** no Slack. Ao abrir o chamado, informe:

- descrição do problema e o que já foi tentado;
- número de patrimônio do equipamento, quando aplicável;
- urgência e impacto no trabalho.

Chamados abertos por mensagem direta para um analista podem não ser registrados e não entram na fila oficial.

## SLA de atendimento

| Prioridade | Prazo de primeira resposta |
| --- | --- |
| Crítica | 2 horas |
| Alta | 8 horas úteis |
| Média | 2 dias úteis |
| Baixa | 5 dias úteis |

São considerados **críticos**: indisponibilidade de sistema que impede o trabalho de uma equipe inteira, incidente de segurança e perda de dados.

## VPN

O acesso remoto à rede interna usa o cliente **WireGuard**. A autenticação exige **2FA** (segundo fator) e o uso do notebook corporativo. O guia de instalação está disponível no portal do colaborador, na seção TI > Acesso Remoto.

## Senhas

- As senhas corporativas devem ter no mínimo **12 caracteres**, com letras, números e símbolos.
- A troca é obrigatória a cada **90 dias**.
- O gerenciador de senhas oficial é o **Bitwarden**; não armazene senhas em arquivos ou planilhas.
- Nunca compartilhe senhas por e-mail, Slack ou telefone.

## Equipamentos

Os notebooks são substituídos a cada **3 anos**. Em caso de defeito, abra um chamado de prioridade alta e não tente reparar o equipamento por conta própria. Equipamentos danificados por mau uso podem gerar cobrança conforme o contrato.

## Backup e armazenamento

Use exclusivamente o **Google Drive corporativo** para arquivos de trabalho. É proibido armazenar dados da empresa em contas pessoais ou pendrives não criptografados. A TI não faz backup de arquivos salvos apenas no disco local.

## Incidentes de segurança

Qualquer suspeita de phishing, vazamento ou acesso indevido deve ser reportada em até **1 hora** para **security@nimbus.example**. Não clique em links suspeitos e não apague evidências antes da orientação do time de segurança.
