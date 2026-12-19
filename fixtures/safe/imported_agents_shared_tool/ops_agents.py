"""Ops agent: uses the shared, approval-gated diagnostic tool."""

from agents import Agent

from tools import run_diagnostic

ops_agent = Agent(name="Ops", instructions="Diagnose the issue on the host.", tools=[run_diagnostic])
