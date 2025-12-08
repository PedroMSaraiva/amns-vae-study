# Variational Auto-Encoder para MNIST

Uma implementação moderna em PyTorch de Variational Auto-Encoder (VAE) para MNIST/FashionMNIST baseada em [Auto-Encoding Variational Bayes](https://arxiv.org/pdf/1312.6114) por Kingma et al.

## ✨ Funcionalidades

* 🎨 **Exploração do Espaço Latente**: Interpolação e operações aritméticas
* 📊 **Múltiplas Visualizações**: Manifolds 2D/3D, t-SNE, UMAP
* 🎬 **Treinamento Animado**: GIFs gerados automaticamente mostrando a evolução
* 🎯 **Dois Datasets**: Dígitos MNIST e roupas FashionMNIST

---

## 🚀 Início Rápido

### Instalação
```bash
# Usando pip
git clone https://github.com/PedroMSaraiva/amns-vae-study.git

cd amns-vae-study/
# Usando uv (recomendado)
uv sync
# ou com pip (certifique-se de estar em um venv)
pip install -r requirements.txt
```

### Treinamento Básico
```bash
# Treinar no MNIST
python run_main.py --dim_z 20 --num_epochs 60

# Treinar no FashionMNIST
python run_main.py --dataset FashionMNIST --dim_z 32 --num_epochs 80
```

### Exemplos Avançados
```bash
# Visualização do espaço latente 2D
python run_main.py --dim_z 2 --num_epochs 60 --PMLR

# Visualização do espaço latente 3D
python run_main.py --dim_z 3 --num_epochs 60 --PMLR

# Interpolação no espaço latente
python run_main.py --dim_z 20 --num_epochs 60 --latent_interpolation

# Aritmética no espaço latente (ex: "7 - 1 + 4 = ?")
python run_main.py --dim_z 20 --num_epochs 60 --latent_arithmetic

# Autoencoder de remoção de ruído
python run_main.py --dim_z 20 --num_epochs 40 --add_noise

# Carregar modelo pré-treinado e gerar visualizações
python run_main.py --load_model results/vae_model_z20_e60.pth --visualize_only --latent_interpolation --latent_arithmetic
```

---

## 📊 Resultados

### Qualidade de Reconstrução
Diferentes dimensões latentes produzem qualidade de reconstrução variada:

<table align='center'>
<tr align='center'>
<td>Entrada</td>
<td>2-D</td>
<td>5-D</td>
<td>10-D</td>
<td>20-D</td>
</tr>
<tr>
<td><img src='res/input.jpg' height='150px'></td>
<td><img src='res/dim_2_sample.jpg' height='150px'></td>
<td><img src='res/dim_5_sample.jpg' height='150px'></td>
<td><img src='res/dim_10_sample.jpg' height='150px'></td>
<td><img src='res/dim_20_sample.jpg' height='150px'></td>
</tr>
</table>

### Desempenho de Remoção de Ruído
VAE treinado com ruído salt & pepper aprende a restaurar imagens limpas:

<table align='center'>
<tr align='center'>
<td>Original</td>
<td>Entrada com Ruído</td>
<td>Restaurada</td>
</tr>
<tr>
<td><img src='res/input.jpg' height='280px'></td>
<td><img src='res/input_noise.jpg' height='280px'></td>
<td><img src='res/denoising.jpg' height='280px'></td>
</tr>
</table>

### Manifold do Espaço Latente 2D
Visualizando o manifold aprendido com espaço latente de 2 dimensões:

<table align='center'>
<tr align='center'>
<td>Manifold Gerado</td>
<td>Clusters de Dados Rotulados</td>
</tr>
<tr>
<td><img src='res/dim_2_mf.jpg' height='380px'></td>
<td><img src='res/dim_2_cluster.jpg' height='380px'></td>
</tr>
</table>

### 🎬 Evolução do Treinamento (GIFs)
Observe como o modelo aprende ao longo do tempo:

<table align='center'>
<tr align='center'>
<td>Evolução da Reconstrução</td>
</tr>
<tr>
<td><img src='res/PRR_evolution.gif' height='300px'></td>
</tr>
</table>

<table align='center'>
<tr align='center'>
<td>Evolução da Grade 3D do Manifold</td>
<td>Evolução do Espaço Latente 3D</td>
</tr>
<tr>
<td><img src='res/PMLR_3D_grid_evolution.gif' height='280px'></td>
<td><img src='res/PMLR_3D_map_evolution.gif' height='280px'></td>
</tr>
</table>

### 🎨 Exploração do Espaço Latente

#### Interpolação
Transições suaves entre diferentes dígitos no espaço latente:

<table align='center'>
<tr align='center'>
<td>Interpolações no Espaço Latente</td>
</tr>
<tr>
<td><img src='res/latent_interpolation.jpg' height='400px'></td>
</tr>
</table>

#### Operações Aritméticas
Aritmética vetorial no espaço latente (ex: "7 - 1 + 4 = ?"):

<table align='center'>
<tr align='center'>
<td>Aritmética no Espaço Latente</td>
</tr>
<tr>
<td><img src='res/latent_arithmetic.jpg' height='400px'></td>
</tr>
</table>

### 📈 Projeções de Alta Dimensionalidade
Para espaços latentes com `dim_z > 3`, projeções automáticas t-SNE e UMAP:

<table align='center'>
<tr align='center'>
<td>Projeção t-SNE</td>
<td>Projeção UMAP</td>
</tr>
<tr>
<td><img src='res/latent_tsne.jpg' height='280px'></td>
<td><img src='res/latent_umap.jpg' height='280px'></td>
</tr>
</table>

### 📊 Métricas de Treinamento
Geração automática de gráficos do histórico de treinamento:

<table align='center'>
<tr align='center'>
<td>Histórico de Treinamento</td>
</tr>
<tr>
<td><img src='res/training_history.png' height='400px'></td>
</tr>
</table>

---

## ⚙️ Configuração

### Parâmetros Principais
| Parâmetro | Descrição | Padrão | Recomendado |
|-----------|-----------|--------|-------------|
| `--dim_z` | Dimensão do espaço latente | **OBRIGATÓRIO** | 10-32 |
| `--dataset` | Escolha do dataset | `MNIST` | `MNIST` ou `FashionMNIST` |
| `--num_epochs` | Épocas de treinamento | `20` | 40-80 |
| `--batch_size` | Tamanho do lote | `128` | 64-256 |
| `--learn_rate` | Taxa de aprendizado | `1e-3` | `1e-4` a `1e-3` |
| `--n_hidden` | Unidades ocultas | `500` | 256-512 |

### Opções de Visualização
| Flag | Descrição |
|------|-----------|
| `--PRR` | Plotar resultados de reprodução (padrão: True) |
| `--no-PRR` | Desabilitar plots de reprodução |
| `--PMLR` | Plotar aprendizado de manifold (para `dim_z=2` ou `3`) |
| `--latent_interpolation` | Gerar visualizações de interpolação |
| `--latent_arithmetic` | Gerar visualizações de aritmética |

### Persistência do Modelo
| Flag | Descrição |
|------|-----------|
| `--save_model` | Salvar modelo após treinamento (padrão: True) |
| `--no-save_model` | Não salvar modelo |
| `--load_model PATH` | Carregar modelo pré-treinado do PATH |
| `--visualize_only` | Apenas gerar visualizações (requer `--load_model`) |

### Opções de Treinamento
| Flag | Descrição |
|------|-----------|
| `--add_noise` | Adicionar ruído salt & pepper para remoção de ruído |
| `--results_path` | Diretório de saída (padrão: `results/`) |

---

## 📁 Arquivos de Saída

Todos os resultados são salvos no diretório `results/`:

### 📈 Métricas
- `training_history.png` - Curvas de treinamento (Loss, Likelihood, KL-Div)
- `training_history.csv` - Dados brutos de treinamento
- `vae_model_z{dim}_e{epochs}.pth` - Checkpoint do modelo salvo

### 🎬 Animações
- `PRR_evolution.gif` - Evolução da reconstrução
- `PMLR_map_evolution.gif` - Evolução do manifold 2D
- `PMLR_3D_grid_evolution.gif` - Evolução da grade 3D
- `PMLR_3D_map_evolution.gif` - Evolução do scatter 3D

### 🖼️ Imagens
- `PRR_epoch_XX.jpg` - Imagens reconstruídas
- `PMLR_epoch_XX.jpg` - Grade do manifold 2D (dim_z=2)
- `PMLR_map_epoch_XX.jpg` - Gráfico de dispersão 2D (dim_z=2)
- `PMLR_3D_epoch_XX.jpg` - Grade do manifold 3D (dim_z=3)
- `PMLR_3D_map_epoch_XX.jpg` - Gráfico de dispersão 3D (dim_z=3)
- `latent_tsne.jpg` - Projeção t-SNE (dim_z>3)
- `latent_umap.jpg` - Projeção UMAP (dim_z>3)
- `latent_interpolation.jpg` - Interpolações latentes
- `latent_arithmetic.jpg` - Resultados de aritmética latente

---

## 💡 Dicas de Uso

### Configurações Recomendadas

**Teste Rápido** (5 minutos):
```bash
python run_main.py --dim_z 20 --num_epochs 20
```

**Treinamento Padrão** (20 minutos):
```bash
python run_main.py --dim_z 20 --num_epochs 60 --latent_interpolation --latent_arithmetic
```

**Análise Completa** (40 minutos):
```bash
python run_main.py --dim_z 32 --num_epochs 80 --PMLR --latent_interpolation --latent_arithmetic
```

**Exploração de Manifold 2D**:
```bash
python run_main.py --dim_z 2 --num_epochs 60 --PMLR
```

**Exploração de Manifold 3D**:
```bash
python run_main.py --dim_z 3 --num_epochs 60 --PMLR
```

### Diretrizes de Dimensão
- **dim_z = 2**: Perfeito para visualização 2D, qualidade de reconstrução limitada
- **dim_z = 5-10**: Bom equilíbrio, reconstrução decente
- **dim_z = 20-32**: Reconstrução excelente, use t-SNE/UMAP para visualização
- **dim_z = 50+**: Alta capacidade, pode sofrer overfitting em datasets pequenos

### Fluxo de Trabalho de Persistência do Modelo

**1. Treinar e salvar:**
```bash
python run_main.py --dim_z 20 --num_epochs 60
# Modelo salvo automaticamente em: results/vae_model_z20_e60.pth
```

**2. Carregar e visualizar:**
```bash
python run_main.py --load_model results/vae_model_z20_e60.pth \
    --visualize_only \
    --latent_interpolation \
    --latent_arithmetic
```

**3. Retomar treinamento:**
```bash
python run_main.py --load_model results/vae_model_z20_e60.pth \
    --dim_z 20 \
    --num_epochs 40  # Treinará por mais 40 épocas
```

---

## 🧪 Exploração do Espaço Latente

### Interpolação
Gera transições suaves entre diferentes pares de dígitos:
- **Como funciona**: Interpolação linear no espaço latente: `z = (1-α)z₁ + αz₂`
- **Caso de uso**: Entender a continuidade das representações aprendidas
- **Saída**: Grade mostrando 5 pares × 10 passos de interpolação

### Aritmética
Realiza operações vetoriais no espaço latente:
- **Como funciona**: `z_result = z_A - z_B + z_C`, depois decodifica
- **Caso de uso**: Descobrir relações semânticas (similar a word embeddings)
- **Saída**: Equações visuais como "7 - 1 + 4 = ?"
- **Exemplos**: 
  - Remover características: "8 - linha_vertical + curva = 0"
  - Transferir estilo: "7_estilizado - 7_simples + 4_simples = 4_estilizado"

---

## 🔧 Detalhes Técnicos

### Arquitetura
- **Encoder**: `[784] → [500] → [latent_dim × 2]` (média e log_variância)
- **Decoder**: `[latent_dim] → [500] → [784]`
- **Ativação**: ReLU
- **Saida**: Sigmoid (valores de pixel em [0, 1])

### Função de Perda
```
Perda Total = Perda de Reconstrução + Divergência KL
            = -log p(x|z) + KL(q(z|x) || p(z))
```

## 📚 Referências

**Artigo Original:**
- [Auto-Encoding Variational Bayes](https://arxiv.org/pdf/1312.6114) - Kingma & Welling (2013)

**Baseado em:**
- [Tensorflow-mnist-vae](https://github.com/hwalsuklee/tensorflow-mnist-VAE)
- [dl_tutorial/vae](https://github.com/oduerr/dl_tutorial/tree/master/tensorflow/vae)
- [vae-tf](https://github.com/fastforwardlabs/vae-tf)
- [variational-autoencoder](https://github.com/kvfrans/variational-autoencoder)
- [altosaar/vae](https://github.com/altosaar/vae)
