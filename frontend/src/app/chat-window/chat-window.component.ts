import { Component, OnInit } from '@angular/core';
import { ChatService, Turn } from '../chat-service/chat.service';

@Component({
  selector: 'app-chat-window',
  template: `
    <div class="chat-window">
      <div class="messages">
        <app-message-bubble *ngFor="let turn of history" [turn]="turn"></app-message-bubble>
        <div *ngIf="pending$ | async" class="loading">Thinking…</div>
      </div>
      <div class="controls">
        <button (click)="newConversation()">New Conversation</button>
      </div>
    </div>
  `,
  styles: [`
    .chat-window { display: flex; flex-direction: column; height: 100%; }
    .messages { flex: 1; overflow-y: auto; padding: 16px; display: flex; flex-direction: column; }
    .loading { font-style: italic; color: #888; padding: 8px 0; }
    .controls { padding: 8px; border-top: 1px solid #eee; }
  `],
})
export class ChatWindowComponent implements OnInit {
  history: Turn[] = [];
  readonly pending$ = this.chatService.pending$;

  constructor(private chatService: ChatService) {}

  ngOnInit(): void {}

  sendMessage(message: string): void {
    // Append user message immediately before API responds (Property 1)
    this.history = [...this.history, { role: 'user', content: message }];

    this.chatService.sendMessage(message, this.history).subscribe({
      next: (resp) => {
        this.chatService.storeSessionId(resp.session_id);
        // Remove the optimistic user turn, re-add with the full exchange
        const lastUserTurn = this.history[this.history.length - 1];
        this.history = [...this.history, { role: 'assistant', content: resp.reply }];
      },
      error: (err) => {
        // Error preserves existing history (Property 3)
        const errorMsg = err?.error?.error?.message || 'An error occurred. Please try again.';
        this.history = [...this.history, { role: 'assistant', content: errorMsg }];
      },
    });
  }

  newConversation(): void {
    this.history = [];
    this.chatService.newConversation();
  }
}
