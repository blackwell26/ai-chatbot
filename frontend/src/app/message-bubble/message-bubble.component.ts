import { Component, Input } from '@angular/core';
import { Turn } from '../chat-service/chat.service';

@Component({
  selector: 'app-message-bubble',
  template: `
    <div [class]="'bubble ' + turn.role">
      <ng-container *ngIf="turn.role === 'assistant'">
        <markdown [data]="turn.content"></markdown>
      </ng-container>
      <ng-container *ngIf="turn.role === 'user'">
        {{ turn.content }}
      </ng-container>
    </div>
  `,
  styles: [`
    .bubble { padding: 8px 12px; border-radius: 8px; margin: 4px 0; max-width: 80%; }
    .user { background: #d1e8ff; align-self: flex-end; margin-left: auto; }
    .assistant { background: #f0f0f0; align-self: flex-start; }
  `],
})
export class MessageBubbleComponent {
  @Input() turn!: Turn;
}
