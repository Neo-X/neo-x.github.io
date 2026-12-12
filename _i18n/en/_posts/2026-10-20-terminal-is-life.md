---
title: "Terminal is Life"
date: 2026-10-20
description: "How connecting Claude Code to Asana, Google, Slack, Notion, Bluesky, LinkedIn and more turned the terminal into the one place where I get my work done."
summary: "Over the past year I have connected Claude Code to almost every tool I use: Asana, Gmail, Calendar, Drive, Slack, Notion, Bluesky, LinkedIn, my website and my meeting transcripts. The result is that I rarely open a website to do my work anymore. The terminal has become the single place where I read, decide and act, and I think this is where most knowledge work is heading."
category: Article
tags:
   - tools
   - productivity
   - claude-code
   - agents
author: Glen Berseth
authors: Glen Berseth
draft: false
layout: page
type: Article
titleShort: Terminal is Life
---

For most of my career, getting work done has meant visiting websites. Email lives in one tab, the calendar in another, tasks in Asana, lab chat in Slack, course pages in Notion, and social media in three more tabs. Each site has its own login, its own search box, and its own way of hiding the one piece of information I need. I spent a large fraction of my day moving information *between* these sites rather than doing anything with that information.

Over the past year, I have connected each of these tools to [Claude Code](https://claude.com/claude-code), running in a terminal on top of my [Obsidian](https://obsidian.md) notes. The change happened gradually, one small command-line tool at a time, yet the result is substantial: I now rarely open a website to do my work. The terminal has become the one place where I read, decide and act.

## What is connected

Each integration is a small command-line tool that Claude can call. Most took an afternoon to write, and Claude wrote many of them itself after I described what I needed.

- **Asana.** A single CLI creates, updates, searches and completes my tasks. Every task carries a short header listing the Obsidian notes and Google Docs that hold the work in progress, so I or Claude can pick up any task later without searching for where I left off.
- **Google Workspace.** The `gws` CLI ([documentation and setup](https://github.com/googleworkspace/cli)) reaches Gmail, Calendar, Drive, Docs and Sheets across my university, startup and personal accounts. In a single conversation, Claude can find an email thread, draft a reply in my voice, check my calendar for conflicts, and pull numbers out of a budget spreadsheet.
- **Slack.** Claude reads channels and threads, searches the lab workspace, and sends messages for me. Every message it sends starts with a :robot_face: so my students can tell that an AI tool posted the message, and I approve each message before it goes out.
- **Notion.** Our course pages live in Notion, and a small CLI lets Claude read and edit those pages as markdown.
- **Bluesky and LinkedIn.** When I write a post like this one, Claude drafts the social media posts, and a script shares the post on Bluesky and LinkedIn with its cover image. (I also tried to connect X (Twitter), but posting through the X API is no longer free, so I still post to X by hand.)
- **My website and CV.** Adding a new paper updates both my website bibliography and my CV in one step.
- **Meetings.** A [local WhisperX-based transcriber](https://github.com/Neo-X/auto_transcribr), which I have shared publicly, records and transcribes my Zoom and Meet calls. Claude then summarizes each transcript, links the meeting to earlier meetings with the same people, and turns the action items into Asana tasks.
- **Fellow.** Claude is connected to [Fellow](https://fellow.ai), my meeting transcription service, which keeps track of meeting notes and makes it much easier to write reports, grants and to-dos for everybody.
- **Hugging Face.** Claude uploads and processes datasets on the Hugging Face Hub directly, which makes working with datasets easy.
- **Weights & Biases.** Claude pulls the plots and data for my experiments straight from Weights & Biases and turns them into figures on my computer that I can insert directly into papers.
- **The command line itself.** GitHub, the Mila cluster, and every other tool that already had a CLI came along for free.

On top of these tools sit a couple of dozen *skills*: short written routines for recurring jobs. A morning routine processes yesterday's meetings, checks today's calendar for overlaps, and cross-references both against my task list. Another skill sweeps my email and notes for requests I have not yet tracked, and a third reminds students the evening before our meetings to share their slides. I dictate most of my prompts, so I also keep a small dataset of the words Whisper gets wrong, which I use to fine-tune the model on my own voice.

## Why the terminal wins

Each integration on its own saves a few minutes. The larger gain comes from having every tool reachable from the same place, because the work that used to happen *between* websites disappears.

Consider a request that arrives by email, such as updating the details of a grant application. Previously, I first had to find the relevant file in Google Drive before I could make any changes, then search through my email for the information the update depended on. Often that information was not in my email at all, and I had to search yet another website, such as the funder's page, to find the deadlines. Each step took a significant amount of clicking and searching, my search terms were not always the right ones, and many online interfaces are cumbersome to navigate.

Instead, I keep a single source of information in my Obsidian notes. I own those notes, and I do not need the internet to use them or to do my work. Around the notes, my laptop runs a collection of programs and a growing amount of Python code that removes the layers between each piece of software. Writing these connections as code also enforces more structure than clicking through websites, which improves the reproducibility of the automations I build on top of them.

I prefer building these connections myself over using MCP connections. Each tool accesses its service through clear API keys and connection code, which makes it easy to switch between language models and AI tools, and lets my own code use all of the same connections.

For this reason, I think of the terminal less as a tool and more as the *interface to information*. Websites are built for a person to browse, on the assumption that a human clicks through each page. Once an agent can read from and write to these services directly, the website becomes an unnecessary intermediate step. What matters is one central location that holds my notes and context, from which every service is one command away.

## What still needs care

Some work should not run without oversight. I review anything that goes out under my name, such as an email, a Slack message or a social media post, before it is sent. Credentials stay in local configuration files rather than in prompts. Each tool is deliberately small and does one job, which keeps the tools easy to check and easy to fix when an API changes. The notes in Obsidian remain the source of truth, so if any one service disappears tomorrow, the knowledge stays with me.

## Where this is going

I expect many people to work this way within a few years, not necessarily in a terminal, but from one place that holds their context and reaches every service they use. The valuable skill is shifting from knowing where information lives on each website to describing clearly what you want done. For me, that place is the terminal, and it has changed how I spend my day.

Terminal is life.
