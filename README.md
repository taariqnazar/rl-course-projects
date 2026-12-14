# Reinforcement Learning: Course Projects

Projects for the Reinforcement Learning course at Stockholm University (SU).

**Course literature:** Richard S. Sutton and Andrew G. Barto, [*Reinforcement Learning: An Introduction*](http://incompleteideas.net/book/the-book-2nd.html), 2nd edition, MIT Press, 2018. The book is freely available online. The projects refer to it as "Sutton & Barto".

| Project | Topic | Instructions | Helper code |
|---|---|---|---|
| [Project 1](project-1) | Dynamic programming and Monte Carlo methods (Ch. 1–5) | [PDF](project-1/instructions/project-1.pdf) | [helpers](project-1/helpers) |
| [Project 2](project-2) | Temporal-difference learning and function approximation (Ch. 6, 7, 9, 10, 12) | [PDF](project-2/instructions/project-2.pdf) | [helpers](project-2/helpers) |
| [Project 3](project-3) | Policy gradients: PPO with generalised advantage estimation (Ch. 13) | [PDF](project-3/instructions/project-3.pdf) | [helpers](project-3/helpers) |

Each released project folder contains:

- `instructions/`: the assignment as a Typst source and compiled PDF.
- `helpers/`: code you may use in your solution.

## Writing your report

Hand in one typed PDF. Follow the exercise numbering (A1, A2, …) so each answer is easy to find, and put your code in an appendix.

Keep it short. Answer each question with a figure or table and a few sentences that say what it shows. Describe what *you* observed, not what the book says should happen.

**Always include a learning curve** for every method you train: a performance measure that grows as the agent improves, such as the average return or the value of the start state, against episodes, sweeps or steps. Mark the optimum when you know it. Plot the mean over seeds as a line with a shaded ±1 std band, as in the example below. Each project tells you which other figures it needs.

Every figure should:

- have a number and a caption, and be referred to in the text,
- have labelled axes, and a legend when it shows more than one curve,
- use a log axis when values span several orders of magnitude,
- use the same colour for the same method throughout the report,
- show one message; split it into two figures if you need two.

Random results need at least 10 seeds. Say how many you used.

![Example learning curve: average return over episodes, mean over 10 seeds with a ±1 std band](common/figures/example-plot.svg)

*Example of a learning-curve figure (synthetic data).* The helper code includes a function for this plot (`plot_mean_std` in each project's helpers).

## Building the PDFs

```sh
typst compile --root . project-1/instructions/project-1.typ
typst compile --root . project-2/instructions/project-2.typ
typst compile --root . project-3/instructions/project-3.typ
```
