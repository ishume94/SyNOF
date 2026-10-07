from setuptools import setup, find_packages

setup(
    name='synof',
    version='0.1.0',
    packages=find_packages(),
    install_requires=[
        'joblib<1.6',
        'matplotlib',
        'natsort',
        'numpy',
        'pandas',
        'plotly',
        'pyscf',
        'pysr>=2.5.1',
        'sympy',
    ],
    author='Isaac Huidobro-Meezs, Alexandre De Camargo',
    author_email='huidobri@mcmaster.ca',
    description='Symbolic regression for natural orbital functionals (Sy-NOF) from Full CI 2-RDMs',
    long_description=open('README.md').read(),
    long_description_content_type='text/markdown',
    classifiers=[
        'Programming Language :: Python :: 3',
        'License :: OSI Approved :: MIT License',
    ],
)
