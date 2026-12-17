"""Página institucional Sobre o projeto, ODS 11, privacidade e acessibilidade."""

from __future__ import annotations

import streamlit as st

from src.ui import copy, layout


def render() -> None:
    layout.breadcrumb(["Início", "Sobre"])
    layout.page_title(copy.ABOUT_PAGE_TITLE, copy.ABOUT_PAGE_SUBTITLE)

    with st.container(border=True):
        st.markdown("## O que é o Calçada Acessível")
        st.write(
            "O Calçada Acessível é uma iniciativa acadêmica independente voltada ao mapeamento colaborativo "
            "de barreiras nas calçadas de Porto Alegre (RS). Qualquer pessoa pode fotografar um problema "
            "na via, marcar o local no mapa e gerar um texto organizado para registrar a solicitação "
            "no serviço oficial 156 da prefeitura."
        )

    st.write("")
    with st.container(border=True):
        st.markdown("## Como a tecnologia funciona")
        st.write(copy.ABOUT_TECH_LAYMAN)
        st.write(
            "Cada relato recebe um número de protocolo para acompanhamento. Quando há disponibilidade "
            "do serviço de apoio textual, o portal também gera um resumo do risco e um texto formal "
            "pronto para copiar e encaminhar ao atendimento 156."
        )

    st.write("")
    col_ods, col_priv = st.columns(2, gap="large")
    with col_ods:
        with st.container(border=True):
            st.markdown("## Alinhamento ao ODS 11")
            st.write(
                "O projeto apoia o **Objetivo de Desenvolvimento Sustentável 11** da ONU "
                "(Cidades e Comunidades Sustentáveis), especialmente:"
            )
            st.markdown(
                "- **Meta 11.2:** promover mobilidade urbana segura, acessível e inclusiva para todas as pessoas, "
                "com atenção a idosos e pessoas com deficiência.\n"
                "- **Meta 11.7:** ampliar o acesso a espaços públicos seguros, inclusivos e acessíveis."
            )

    with col_priv:
        with st.container(border=True):
            st.markdown("## Privacidade dos dados")
            st.write(
                "Armazenamos apenas o necessário para mapear o problema urbano: a fotografia da calçada, "
                "as coordenadas aproximadas, o endereço/ponto de referência informado e a data do relato."
            )
            st.write(
                "**Não coletamos dados pessoais** como nome, CPF, e-mail ou telefone. Evite incluir "
                "rostos de pessoas ou placas de veículos nas fotos enviadas."
            )

    st.write("")
    with st.container(border=True):
        st.markdown("## Acessibilidade deste portal")
        st.markdown(
            "- **Contraste e leitura:** paleta clara com contraste mínimo WCAG 2.1 AA e modo **Alto contraste** "
            "ativável no topo de todas as páginas.\n"
            "- **Navegação por teclado:** foco visual destacado em todos os botões, campos e links.\n"
            "- **Informação além da cor:** categorias e situações sempre exibem rótulo textual junto do marcador colorido.\n"
            "- **Melhoria futura:** integração opcional com tradução em Libras (VLibras)."
        )

    st.write("")
    with st.container(border=True):
        st.markdown("## Créditos e aviso institucional")
        st.write(copy.FOOTER_DISCLAIMER)
        st.write(
            "Desenvolvido como projeto acadêmico em Análise e Desenvolvimento de Sistemas (Porto Alegre, RS), "
            "combinando visão computacional, geoprocessamento urbano e revisão humana."
        )
