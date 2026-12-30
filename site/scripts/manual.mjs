export const sections = [
  {
    label: 'Get started',
    guides: [
      {
        slug: 'start/notebooks',
        source: 'README.md',
        section: 'Start Jupyter locally',
        description: 'Build the notebook image and run the installed Python examples locally.',
      },
    ],
  },
  {
    label: 'Tutorials',
    guides: [
      {
        slug: 'tutorials/poisson',
        source: 'docs/tutorials/poisson.md',
        description: 'Solve scalar Poisson with UFL and verify Q1 and Q2 convergence.',
      },
    ],
  },
]

export const guides = sections.flatMap(({ guides }) => guides)
