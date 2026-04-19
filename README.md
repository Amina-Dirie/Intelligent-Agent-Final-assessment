# Intelligent Agent: Snake Game with Deep Q-Learning

This project implements an intelligent agent that learns to play the classic Snake game using Deep Q-Learning (DQN), a reinforcement learning technique. The agent explores different neural network architectures and hyperparameters to optimize performance.

## 🎮 Project Overview

The intelligent agent uses a neural network to approximate the Q-function, learning optimal actions through trial and error. The system includes:

- **Snake Game Environment**: Custom implementation with configurable obstacles
- **Deep Q-Network**: Multiple architecture variants for experimentation
- **Training Pipeline**: Comprehensive logging and visualization tools
- **Experiment Framework**: Systematic comparison of different configurations

## 🧠 Architecture

### Neural Network Variants

1. **Baseline**: 2-layer network (11 → 256 → 3)
2. **4-Layer**: Deep network (11 → 256 → 128 → 64 → 3)
3. **Deep**: 5-layer network (11 → 512 → 256 → 128 → 64 → 3)
4. **Wide**: Wide network (11 → 512 → 512 → 3)

### State Representation

The agent observes 11 binary features:
- Danger detection (straight, right, left)
- Current direction (4 directions)
- Food location relative to head (4 directions)

### Action Space

Three possible actions:
- `[1, 0, 0]`: Continue straight
- `[0, 1, 0]`: Turn right
- `[0, 0, 1]`: Turn left

## 🚀 Features

### Core Components

- **Epsilon-Greedy Exploration**: Balances exploration vs exploitation
- **Experience Replay**: Stores and samples past experiences for training
- **Target Network**: Stable learning through separate target networks
- **GPU Acceleration**: Automatic CUDA detection and utilization

### Experiment Configurations

| Experiment | Model Variant | Memory Size | Walls |
|------------|---------------|-------------|-------|
| baseline | baseline | 100,000 | ❌ |
| nn_var1_4layer | 4-layer | 100,000 | ❌ |
| nn_var2_deep | deep | 100,000 | ❌ |
| nn_var3_wide | wide | 100,000 | ❌ |
| mem_small_25000 | baseline | 25,000 | ❌ |
| mem_large_200000 | baseline | 200,000 | ❌ |
| baseline_walls | baseline | 100,000 | ✅ |
| nn_var2_deep_walls | deep | 100,000 | ✅ |
| mem_large_200000_walls | baseline | 200,000 | ✅ |

## 📊 Results & Visualization

The system automatically generates:
- **Training Curves**: Score progression over episodes
- **Performance Metrics**: Average scores, epsilon decay, memory usage
- **Model Checkpoints**: Saved weights for each experiment
- **Summary Statistics**: JSON-formatted experiment results

### Key Performance Visualizations

#### Neural Network Architecture Comparison
![Neural Network Architecture Comparison](report_figures/figure1_nn_architecture_comparison.png)

This figure compares the performance of different neural network architectures, showing how the depth and width of networks affect learning convergence and final performance.

#### Memory Size Impact Analysis
![Memory Size Comparison](report_figures/figure2_memory_size_comparison.png)

The impact of experience replay buffer size on agent performance, demonstrating the trade-off between memory usage and learning stability.

#### Environment Complexity Effects
![Wall Environment Comparison](report_figures/figure3_wall_environment_comparison.png)

Comparison of agent performance in environments with and without obstacles, highlighting the increased challenge and adaptation requirements.

#### Training Performance Example
![Sample Training Curve](results/baseline CPU/plot_training_curve.png)

Example training curve showing score progression and moving average over episodes for the baseline configuration.

#### GPU vs CPU Performance Comparison
![CPU vs GPU Comparison](report_figures/figure4_cpu_vs_gpu_comparison.png)

Performance comparison between CPU and GPU training, demonstrating the significant speedup achieved with CUDA acceleration.

#### Extended Training Analysis
![Extended Training Comparison](report_figures/figure5_extended_training_comparison.png)

Long-term training performance analysis showing how different configurations perform over extended training periods.

## 🛠️ Installation & Setup

### Prerequisites

```bash
pip install torch numpy matplotlib seaborn pandas ipywidgets
```

### Running the Project

1. Open `snake_game_NN.ipynb` in Jupyter/Colab
2. Select experiment configuration from dropdown
3. Adjust episodes and plot frequency as needed
4. Click "Run Experiment" to start training
5. Use "Download Results" to save experiment data

## 📁 Project Structure

```
Intelligent Agent Final assessment/
├── snake_game_NN.ipynb     # Main notebook with implementation
├── README.md               # This file
├── Final Report.pdf        # Detailed project report
├── results/                # Experiment outputs
│   ├── baseline/          # Baseline experiment results
│   ├── nn_var1_4layer/    # 4-layer network results
│   └── ...                # Other experiment folders
└── report_figures/        # Figures for the report
```

## 🎯 Key Parameters

- **Learning Rate**: 0.001
- **Discount Factor (γ)**: 0.9
- **Batch Size**: 1000
- **Max Memory**: 100,000 (configurable)
- **Block Size**: 20 pixels
- **Game Speed**: 40 FPS

## 📈 Performance Metrics

The agent is evaluated on:
- **Score**: Food collected per episode
- **Average Score (100 episodes)**: Rolling average performance
- **Convergence**: Episodes needed to reach stable performance
- **Survival Time**: Steps before game over

## 🔬 Research Questions

This project investigates:
1. How neural network architecture affects learning performance
2. Impact of experience replay buffer size
3. Effect of environmental complexity (walls vs no walls)
4. Optimal hyperparameter configurations

## 🏆 Achievements

- Successfully implements Deep Q-Learning for Snake game
- Comprehensive experimentation framework
- Automated result generation and visualization
- GPU-accelerated training for faster convergence
- Modular design for easy experimentation

## 📚 Technical Details

### Deep Q-Learning Algorithm

1. **Initialize** Q-network with random weights
2. **For each episode**:
   - Observe current state
   - Select action using ε-greedy policy
   - Execute action and observe reward, next state
   - Store experience in replay buffer
   - Sample random batch from buffer
   - Train Q-network using Bellman equation
   - Update ε (exploration rate)

### Loss Function

```
L = E[(r + γ * max(Q(s', a')) - Q(s, a))²]
```

## 🔧 Customization

### Adding New Experiments

```python
experiment_configs["new_experiment"] = {
    "model_variant": "baseline",
    "memory_size": 50000,
    "use_walls": False,
}
```

### Modifying Network Architecture

Add new variants to `DynamicQNet` class:

```python
elif variant == "new_variant":
    self.net = nn.Sequential(
        nn.Linear(input_size, 256),
        nn.ReLU(),
        nn.Linear(256, output_size),
    )
```

## 📝 License

This project is for educational purposes as part of an intelligent agent assessment.

## 🤝 Contributing

Feel free to submit issues or enhancement requests to improve the agent's performance or add new features.

---

**Note**: This project was developed as a final assessment for an intelligent agent course, demonstrating practical implementation of reinforcement learning concepts.