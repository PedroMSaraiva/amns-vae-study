#!/usr/bin/env python3
"""
Script para executar múltiplas variações do run_main.py e salvar
as visualizações t-SNE e UMAP com nomes descritivos.

Uso:
    python run_experiments.py
"""

import subprocess
import os
import shutil
from pathlib import Path
from datetime import datetime
import argparse
from typing import List, Dict, Any


def run_experiment(params: Dict[str, Any], results_dir: str = "results", 
                   output_dir: str = "experiments") -> bool:
    """
    Executa um experimento com os parâmetros fornecidos e salva as visualizações.
    
    Args:
        params: Dicionário com os parâmetros do experimento
        results_dir: Diretório onde run_main.py salva os resultados
        output_dir: Diretório onde salvar as visualizações renomeadas
        
    Returns:
        True se o experimento foi executado com sucesso, False caso contrário
    """
    # Criar diretório de saída se não existir
    os.makedirs(output_dir, exist_ok=True)
    
    # Construir comando
    cmd = ["python", "run_main.py"]
    
    # Adicionar parâmetros obrigatórios
    cmd.extend(["--dim_z", str(params["dim_z"])])
    cmd.extend(["--num_epochs", str(params["num_epochs"])])
    
    # Adicionar parâmetros opcionais
    if "dataset" in params:
        cmd.extend(["--dataset", params["dataset"]])
    
    if "n_hidden" in params:
        cmd.extend(["--n_hidden", str(params["n_hidden"])])
    
    if "learn_rate" in params:
        cmd.extend(["--learn_rate", str(params["learn_rate"])])
    
    if "batch_size" in params:
        cmd.extend(["--batch_size", str(params["batch_size"])])
    
    if params.get("no_PRR", False):
        cmd.append("--no-PRR")
    
    if params.get("add_noise", False):
        cmd.append("--add_noise")
    
    # Gerar nome descritivo para os arquivos
    name_parts = [
        f"dim{params['dim_z']}",
        f"ep{params['num_epochs']}"
    ]
    
    if "dataset" in params and params["dataset"] != "MNIST":
        name_parts.append(params["dataset"].lower())
    
    if params.get("add_noise", False):
        name_parts.append("noise")
    
    if "n_hidden" in params and params["n_hidden"] != 500:
        name_parts.append(f"hidden{params['n_hidden']}")
    
    if "learn_rate" in params and params["learn_rate"] != 1e-3:
        lr_str = str(params["learn_rate"]).replace(".", "").replace("-", "")
        name_parts.append(f"lr{lr_str}")
    
    base_name = "_".join(name_parts)
    
    print(f"\n{'='*80}")
    print(f"Executando experimento: {base_name}")
    print(f"Comando: {' '.join(cmd)}")
    print(f"{'='*80}\n")
    
    # Executar comando
    try:
        result = subprocess.run(cmd, check=True, capture_output=False)
        
        # Aguardar um pouco para garantir que os arquivos foram salvos
        import time
        time.sleep(1)
        
        # Copiar e renomear arquivos de visualização
        files_to_copy = {
            "latent_tsne.jpg": f"latent_tsne_{base_name}.jpg",
            "latent_umap.jpg": f"latent_umap_{base_name}.jpg"
        }
        
        copied_files = []
        for src_file, dst_file in files_to_copy.items():
            src_path = os.path.join(results_dir, src_file)
            dst_path = os.path.join(output_dir, dst_file)
            
            if os.path.exists(src_path):
                shutil.copy2(src_path, dst_path)
                copied_files.append(dst_file)
                print(f"✓ Copiado: {dst_file}")
            else:
                print(f"⚠ Arquivo não encontrado: {src_file} (pode ser que dim_z <= 3)")
        
        if copied_files:
            print(f"✓ Experimento '{base_name}' concluído! {len(copied_files)} arquivo(s) salvos.")
        else:
            print(f"⚠ Experimento '{base_name}' concluído, mas nenhuma visualização foi gerada.")
        
        return True
        
    except subprocess.CalledProcessError as e:
        print(f"✗ Erro ao executar experimento '{base_name}': {e}")
        return False
    except Exception as e:
        print(f"✗ Erro inesperado no experimento '{base_name}': {e}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Executa múltiplas variações do run_main.py e salva visualizações"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="experiments",
        help="Diretório para salvar as visualizações (padrão: experiments)"
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        default="results",
        help="Diretório onde run_main.py salva resultados (padrão: results)"
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Executar apenas experimentos rápidos (poucas épocas)"
    )
    
    args = parser.parse_args()
    
    # Definir experimentos
    if args.quick:
        # Experimentos rápidos para teste
        experiments = [
            {"dim_z": 10, "num_epochs": 10},
            {"dim_z": 20, "num_epochs": 10},
            {"dim_z": 32, "num_epochs": 10},
        ]
    else:
        # Experimentos completos
        experiments = [
            
            {"dim_z": 2, "num_epochs": 20},
            {"dim_z": 2, "num_epochs": 40},
            {"dim_z": 2, "num_epochs": 60},
            {"dim_z": 2, "num_epochs": 80},
            {"dim_z": 2, "num_epochs": 100},
            
            # Variações de dimensão latente
            {"dim_z": 5, "num_epochs": 20},
            {"dim_z": 5, "num_epochs": 40},
            {"dim_z": 5, "num_epochs": 60},
            {"dim_z": 5, "num_epochs": 80},
            {"dim_z": 5, "num_epochs": 100},
            
            {"dim_z": 10, "num_epochs": 20},
            {"dim_z": 10, "num_epochs": 40},
            {"dim_z": 10, "num_epochs": 60},
            {"dim_z": 10, "num_epochs": 80},
            {"dim_z": 10, "num_epochs": 100},
            
            {"dim_z": 20, "num_epochs": 20},
            {"dim_z": 20, "num_epochs": 40},
            {"dim_z": 20, "num_epochs": 60},
            {"dim_z": 20, "num_epochs": 80},
            {"dim_z": 20, "num_epochs": 100},
            
            
            {"dim_z": 32, "num_epochs": 20},
            {"dim_z": 32, "num_epochs": 40},
            {"dim_z": 32, "num_epochs": 60},
            {"dim_z": 32, "num_epochs": 80},
            {"dim_z": 32, "num_epochs": 100},
            
            
            {"dim_z": 50, "num_epochs": 20},
            {"dim_z": 50, "num_epochs": 40},
            {"dim_z": 50, "num_epochs": 60},
            {"dim_z": 50, "num_epochs": 80},
            {"dim_z": 50, "num_epochs": 100},           
            
        ]
    
    print(f"\n{'='*80}")
    print(f"Iniciando execução de {len(experiments)} experimentos")
    print(f"Diretório de saída: {os.path.abspath(args.output_dir)}")
    print(f"{'='*80}\n")
    
    # Executar experimentos
    successful = 0
    failed = 0
    
    start_time = datetime.now()
    
    for i, exp_params in enumerate(experiments, 1):
        print(f"\n[{i}/{len(experiments)}] ", end="")
        
        if run_experiment(exp_params, args.results_dir, args.output_dir):
            successful += 1
        else:
            failed += 1
    
    end_time = datetime.now()
    duration = end_time - start_time
    
    # Resumo
    print(f"\n{'='*80}")
    print("RESUMO DOS EXPERIMENTOS")
    print(f"{'='*80}")
    print(f"Total de experimentos: {len(experiments)}")
    print(f"Sucesso: {successful}")
    print(f"Falhas: {failed}")
    print(f"Tempo total: {duration}")
    print(f"Visualizações salvas em: {os.path.abspath(args.output_dir)}")
    print(f"{'='*80}\n")
    
    # Listar arquivos gerados
    if os.path.exists(args.output_dir):
        files = sorted([f for f in os.listdir(args.output_dir) if f.endswith('.jpg')])
        if files:
            print(f"Arquivos gerados ({len(files)}):")
            for f in files:
                print(f"  - {f}")
        else:
            print("Nenhum arquivo foi gerado.")


if __name__ == "__main__":
    main()

